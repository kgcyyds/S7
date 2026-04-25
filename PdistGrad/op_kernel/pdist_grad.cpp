#include "kernel_operator.h"

using namespace AscendC;

class PdistGradKernel_0
{
public:
    __aicore__ inline PdistGradKernel_0() {}
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR input, GM_ADDR pdist, GM_ADDR out, int n, int m, float p, int bigCoreNum, int bigCoreProcessNum, int smallCoreProcessNum, TPipe *pipe)
    {
        int coreNum = GetBlockIdx();
        this->n = n;
        this->m = m;
        this->p = p;
        this->st = coreNum * bigCoreProcessNum;
        if (coreNum < bigCoreNum)
            this->ed = this->st + bigCoreProcessNum;
        else
        {
            this->st -= (bigCoreProcessNum - smallCoreProcessNum) * (coreNum - bigCoreNum);
            this->ed = this->st + smallCoreProcessNum;
        }
        gradGm.SetGlobalBuffer((__gm__ float *)grad, n * (n - 1) / 2);
        inputGm.SetGlobalBuffer((__gm__ float *)input, n * m);
        pdistGm.SetGlobalBuffer((__gm__ float *)pdist, n * (n - 1) / 2);
        outGm.SetGlobalBuffer((__gm__ float *)out, n * m);
        if (coreNum == 0)
            InitGlobalMemory(outGm, n * m, (float)0);
        pipe->InitBuffer(Qin1, 2, tileDataNum * 4);
        pipe->InitBuffer(Qin2, 2, (tileDataNum + 1) * 4);
        pipe->InitBuffer(Qout1, 2, tileDataNum * 4);
        pipe->InitBuffer(Qout2, 2, tileDataNum * 4);
    }
    __aicore__ inline void Process()
    {
        SyncAll();
        DataCopyExtParams copyParams{1, (uint32_t)(m * sizeof(float)), 0, 0, 0};
        for (int op = 0; op < 2; op ++)
        {
            if (op == 1) 
            {
                int x = st, y = ed;
                st = n - y;
                ed = n - x;
                if (ed == n) ed = n - 1;
            }
            if (p == 1)
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float g = gradGm.GetValue(idx);
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            Sub(x2, x1, x2, num);
                            Sign(y2, x2, num);
                            Muls(y2, y2, -g, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
            else if (p == 2)
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float norm = pdistGm.GetValue(idx), g = gradGm.GetValue(idx);
                            if (norm == 0) continue;
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            Sub(x2, x1, x2, num);
                            Muls(y2, x2, -g / norm, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
            else if (p == 3)
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float norm = pdistGm.GetValue(idx), g = gradGm.GetValue(idx);
                            if (norm == 0) continue;
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            Sub(x2, x1, x2, num);
                            Sign(y2, x2, num);
                            Mul(x2, x2, x2, num);
                            g /= norm * norm;
                            Mul(y2, y2, x2, num);
                            Muls(y2, y2, -g, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
            else
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float norm = pdistGm.GetValue(idx), g = gradGm.GetValue(idx);
                            if (norm == 0) continue;
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            x2.SetValue(num, norm);
                            Sub(x2, x1, x2, num);
                            Sign(y2, x2, num);
                            Abs(x2, x2, num);
                            Log(x2, x2, num + 1);
                            Muls(x2, x2, p - 1, num + 1);
                            Exp(x2, x2, num + 1);
                            g /= x2.GetValue(num);
                            Mul(y2, y2, x2, num);
                            Muls(y2, y2, -g, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
        }
    }
private:
    GlobalTensor<float> gradGm, inputGm, pdistGm, outGm;
    TQue<QuePosition::VECIN, 2> Qin1, Qin2;
    TQue<QuePosition::VECOUT, 2> Qout1, Qout2;
    int n, m, st, ed, tileDataNum = 5000;
    float p;
};

class PdistGradKernel_1
{
public:
    __aicore__ inline PdistGradKernel_1() {}
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR input, GM_ADDR pdist, GM_ADDR out, int n, int m, float p, int bigCoreNum, int bigCoreProcessNum, int smallCoreProcessNum, TPipe *pipe)
    {
        int coreNum = GetBlockIdx();
        this->n = n;
        this->m = m;
        this->p = p;
        this->st = coreNum * bigCoreProcessNum;
        if (coreNum < bigCoreNum)
            this->ed = this->st + bigCoreProcessNum;
        else
        {
            this->st -= (bigCoreProcessNum - smallCoreProcessNum) * (coreNum - bigCoreNum);
            this->ed = this->st + smallCoreProcessNum;
        }
        gradGm.SetGlobalBuffer((__gm__ float *)grad, n * (n - 1) / 2);
        inputGm.SetGlobalBuffer((__gm__ float *)input, n * m);
        pdistGm.SetGlobalBuffer((__gm__ float *)pdist, n * (n - 1) / 2);
        outGm.SetGlobalBuffer((__gm__ float *)out, n * m);
        if (coreNum == 0)
            InitGlobalMemory(outGm, n * m, (float)0);
        pipe->InitBuffer(Qin1, 2, tileDataNum * 4);
        pipe->InitBuffer(Qin2, 2, (tileDataNum + 1) * 4);
        pipe->InitBuffer(Qout1, 2, tileDataNum * 4);
        pipe->InitBuffer(Qout2, 2, tileDataNum * 4);
    }
    __aicore__ inline void Process()
    {
        SyncAll();
        DataCopyExtParams copyParams{1, (uint32_t)(m * sizeof(float)), 0, 0, 0};
        for (int op = 0; op < 2; op ++)
        {
            if (op == 1) 
            {
                int x = st, y = ed;
                st = n - y - 1;
                ed = n - x - 1;
            }
            if (p == 1)
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float g = gradGm.GetValue(idx);
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            Sub(x2, x1, x2, num);
                            Sign(y2, x2, num);
                            Muls(y2, y2, -g, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
            else if (p == 2)
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float norm = pdistGm.GetValue(idx), g = gradGm.GetValue(idx);
                            if (norm == 0) continue;
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            Sub(x2, x1, x2, num);
                            Muls(y2, x2, -g / norm, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
            else if (p == 3)
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float norm = pdistGm.GetValue(idx), g = gradGm.GetValue(idx);
                            if (norm == 0) continue;
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            Sub(x2, x1, x2, num);
                            Sign(y2, x2, num);
                            Mul(x2, x2, x2, num);
                            g /= norm * norm;
                            Mul(y2, y2, x2, num);
                            Muls(y2, y2, -g, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
            else
            {
                for (int i = st; i < ed; i ++)
                {
                    int loop = (m + tileDataNum - 1) / tileDataNum;
                    int num = tileDataNum;
                    for (int t = 0; t < loop; t ++)
                    {
                        if (t == loop - 1 && m % tileDataNum)
                            num = m % tileDataNum;
                        copyParams.blockLen = num * sizeof(float);
                        LocalTensor<float> x1 = Qin1.AllocTensor<float>();
                        DataCopy(x1, inputGm[i * m + t * tileDataNum], (num + 7) / 8 * 8);
                        Qin1.EnQue(x1);
                        x1 = Qin1.DeQue<float>();
                        LocalTensor<float> y1 = Qout1.AllocTensor<float>();
                        Duplicate(y1, (float)0, num);
                        int idx = i * n - i * (i + 1) / 2;
                        for (int j = i + 1; j < n; j ++, idx ++)
                        {
                            float norm = pdistGm.GetValue(idx), g = gradGm.GetValue(idx);
                            if (norm == 0) continue;
                            LocalTensor<float> x2 = Qin2.AllocTensor<float>();
                            DataCopy(x2, inputGm[j * m + t * tileDataNum], (num + 7) / 8 * 8);
                            Qin2.EnQue(x2);
                            x2 = Qin2.DeQue<float>();
                            LocalTensor<float> y2 = Qout2.AllocTensor<float>();
                            x2.SetValue(num, norm);
                            Sub(x2, x1, x2, num);
                            Sign(y2, x2, num);
                            Abs(x2, x2, num);
                            Log(x2, x2, num + 1);
                            Muls(x2, x2, p - 1, num + 1);
                            Exp(x2, x2, num + 1);
                            g /= x2.GetValue(num);
                            Mul(y2, y2, x2, num);
                            Muls(y2, y2, -g, num);
                            Sub(y1, y1, y2, num);
                            Qin2.FreeTensor(x2);
                            Qout2.EnQue(y2);
                            y2 = Qout2.DeQue<float>();
                            SetAtomicAdd<float>();
                            DataCopyPad(outGm[j * m + t * tileDataNum], y2, copyParams);
                            SetAtomicNone();
                            Qout2.FreeTensor(y2);
                        }
                        Qout1.EnQue(y1);
                        y1 = Qout1.DeQue<float>();
                        SetAtomicAdd<float>();
                        DataCopyPad(outGm[i * m + t * tileDataNum], y1, copyParams);
                        SetAtomicNone();
                        Qin1.FreeTensor(x1);
                        Qout1.FreeTensor(y1);
                    }
                }
            }
        }
    }
private:
    GlobalTensor<float> gradGm, inputGm, pdistGm, outGm;
    TQue<QuePosition::VECIN, 2> Qin1, Qin2;
    TQue<QuePosition::VECOUT, 2> Qout1, Qout2;
    int n, m, st, ed, tileDataNum = 5000;
    float p;
};

extern "C" __global__ __aicore__ void pdist_grad(GM_ADDR grad, GM_ADDR input, GM_ADDR pdist, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    if (TILING_KEY_IS(0))
    {
        TPipe pipe;
        PdistGradKernel_0 op;
        op.Init(grad, input, pdist, out, tiling_data.n, tiling_data.m, tiling_data.p, tiling_data.bigCoreNum, tiling_data.bigCoreProcessNum, tiling_data.smallCoreProcessNum, &pipe);
        op.Process();
    }
    else if (TILING_KEY_IS(1))
    {
        TPipe pipe;
        PdistGradKernel_1 op;
        op.Init(grad, input, pdist, out, tiling_data.n, tiling_data.m, tiling_data.p, tiling_data.bigCoreNum, tiling_data.bigCoreProcessNum, tiling_data.smallCoreProcessNum, &pipe);
        op.Process();
    }
}