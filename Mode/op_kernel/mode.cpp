#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
class ModeKernel_1
{
public:
    __aicore__ inline ModeKernel_1() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR values, GM_ADDR indices, int row, int col, int bigCoreNum, int bigCoreProcessNum, int smallCoreProcessNum, TPipe *pipe)
    {
        int coreNum = GetBlockIdx();
        int globalBufferIndex = coreNum * bigCoreProcessNum;
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>)
            this->N = 45000;
        else
            this->N = 15000;
        this->row = row;
        this->col = col;
        if (coreNum < bigCoreNum)
            this->processNum = bigCoreProcessNum;
        else
        {
            this->processNum = smallCoreProcessNum;
            globalBufferIndex -= (bigCoreProcessNum - smallCoreProcessNum) * (coreNum - bigCoreNum);
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + globalBufferIndex * col, processNum * col);
        valuesGm.SetGlobalBuffer((__gm__ T *)values + globalBufferIndex, processNum);
        indicesGm.SetGlobalBuffer((__gm__ int64_t *)indices + globalBufferIndex, processNum);
        pipe->InitBuffer(Qout_val, 1, processNum * sizeof(T));
        pipe->InitBuffer(Qout_idx, 1, processNum * sizeof(int64_t));
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>)
        {
            pipe->InitBuffer(QK, N * sizeof(int16_t));
            pipe->InitBuffer(QV, N * sizeof(int16_t));
        }
        else
        {
            pipe->InitBuffer(QK, N * sizeof(T));
            pipe->InitBuffer(QV, N * sizeof(int32_t));
        }
    }
    __aicore__ inline void Process()
    {
        LocalTensor<T> out_val = Qout_val.AllocTensor<T>();
        LocalTensor<int64_t> out_idx = Qout_idx.AllocTensor<int64_t>();
        if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>)
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<int32_t> v = QV.Get<int32_t>();
                Duplicate(v, (int32_t)0, N);
                count_maxv = 0;
                int offset = i * col;
                for (int j = 0; j < col; j ++, offset ++)
                {
                    T val = inputGm.GetValue(offset);
                    uint8_t val_uint8 = val;
                    v.SetValue(val_uint8, v.GetValue(val_uint8) + 1);
                    if (v.GetValue(val_uint8) > count_maxv || (v.GetValue(val_uint8) == count_maxv && maxv > val))
                    {
                        count_maxv = v.GetValue(val_uint8);
                        maxv = val;
                        idx = j;
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        else if constexpr (std::is_same_v<T, int64_t>)
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<T> k = QK.Get<T>();
                LocalTensor<int32_t> v = QV.Get<int32_t>();
                count_zero = 0;
                count_maxv = 0;
                Duplicate(v, (int32_t)0, N);
                Cast(k, v, RoundMode::CAST_NONE, N);
                int offset = i * col;
                for (int j = 0; j < col; j ++, offset ++)
                {
                    T val = inputGm.GetValue(offset);
                    if (val == 0)
                    {
                        count_zero ++;
                        if (count_zero > count_maxv || (count_zero == count_maxv && maxv > 0))
                        {
                            count_maxv = count_zero;
                            maxv = 0;
                            idx = j;
                        }
                    }
                    else
                    {
                        int t = (val % N + N) % N;
                        while(k.GetValue(t) != 0 && k.GetValue(t) != val)
                        {
                            t ++;
                            if (t == N) t = 0;
                        }
                        k.SetValue(t, val);
                        v.SetValue(t, v.GetValue(t) + 1);
                        if (v.GetValue(t) > count_maxv || (v.GetValue(t) == count_maxv && maxv > val))
                        {
                            count_maxv = v.GetValue(t);
                            maxv = val;
                            idx = j;
                        }
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        else if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>)
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<int16_t> k = QK.Get<int16_t>();
                LocalTensor<int16_t> v = QV.Get<int16_t>();
                count_zero = 0;
                count_maxv = 0;
                Duplicate(k, (int16_t)-1, N);
                Duplicate(v, (int16_t)0, N);
                int offset = i * col;
                for (int j = 0; j < col; j ++)
                {
                    float val = inputGm.GetValue(offset + j);
                    // int t = (reinterpret_cast<int&>(val) & (32767));
                    int t = (reinterpret_cast<int&>(val) & (65535)) % N;
                    while(k.GetValue(t) != -1 && (float)inputGm.GetValue(k.GetValue(t) + offset) != val)
                    {
                        t ++;
                        if (t == N) t = 0;
                    }
                    k.SetValue(t, j);
                    v.SetValue(t, v.GetValue(t) + 1);
                    if (v.GetValue(t) > count_maxv || (v.GetValue(t) == count_maxv && (float)maxv > val))
                    {
                        count_maxv = v.GetValue(t);
                        maxv = val;
                        idx = j;
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        else
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<T> k = QK.Get<T>();
                LocalTensor<int32_t> v = QV.Get<int32_t>();
                count_zero = 0;
                count_maxv = 0;
                Duplicate(k, (T)0, N);
                Duplicate(v, (int32_t)0, N);
                int offset = i * col;
                for (int j = 0; j < col; j ++, offset ++)
                {
                    T val = inputGm.GetValue(offset);
                    if (val == 0)
                    {
                        count_zero ++;
                        if (count_zero > count_maxv || (count_zero == count_maxv && maxv > 0))
                        {
                            count_maxv = count_zero;
                            maxv = 0;
                            idx = j;
                        }
                    }
                    else
                    {
                        int val_int = (int)val;
                        int t = (val_int % N + N) % N;
                        while(k.GetValue(t) != 0 && k.GetValue(t) != val)
                        {
                            t ++;
                            if (t == N) t = 0;
                        }
                        k.SetValue(t, val);
                        v.SetValue(t, v.GetValue(t) + 1);
                        if (v.GetValue(t) > count_maxv || (v.GetValue(t) == count_maxv && maxv > val))
                        {
                            count_maxv = v.GetValue(t);
                            maxv = val;
                            idx = j;
                        }
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        DataCopyExtParams copyParamsVal{1, (uint32_t)(processNum * sizeof(T)), 0, 0, 0};
        DataCopyExtParams copyParamsIdx{1, (uint32_t)(processNum * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(valuesGm, out_val, copyParamsVal);
        DataCopyPad(indicesGm, out_idx, copyParamsIdx);
        Qout_val.FreeTensor(out_val);
        Qout_idx.FreeTensor(out_idx);
    }
private:
    GlobalTensor<T> inputGm, valuesGm;
    GlobalTensor<int64_t> indicesGm;
    TQue<QuePosition::VECOUT, 1> Qout_val, Qout_idx;
    TBuf<QuePosition::VECCALC> QK, QV;
    int N, row, col, processNum;
    int count_zero, count_maxv, idx;
    T maxv;
};


template <typename T>
class ModeKernel_0
{
public:
    __aicore__ inline ModeKernel_0() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR values, GM_ADDR indices, int row, int col, int bigCoreNum, int bigCoreProcessNum, int smallCoreProcessNum, TPipe *pipe)
    {
        int coreNum = GetBlockIdx();
        int globalBufferIndex = coreNum * bigCoreProcessNum;
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>)
            this->N = 22000;
        else
            this->N = 15000;
        this->row = row;
        this->col = col;
        if (coreNum < bigCoreNum)
            this->processNum = bigCoreProcessNum;
        else
        {
            this->processNum = smallCoreProcessNum;
            globalBufferIndex -= (bigCoreProcessNum - smallCoreProcessNum) * (coreNum - bigCoreNum);
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + globalBufferIndex);
        valuesGm.SetGlobalBuffer((__gm__ T *)values + globalBufferIndex, processNum);
        indicesGm.SetGlobalBuffer((__gm__ int64_t *)indices + globalBufferIndex, processNum);
        pipe->InitBuffer(Qout_val, 1, processNum * sizeof(T));
        pipe->InitBuffer(Qout_idx, 1, processNum * sizeof(int64_t));
        pipe->InitBuffer(QK, N * sizeof(T));
        pipe->InitBuffer(QV, N * sizeof(int32_t));
    }
    __aicore__ inline void Process()
    {
        LocalTensor<T> out_val = Qout_val.AllocTensor<T>();
        LocalTensor<int64_t> out_idx = Qout_idx.AllocTensor<int64_t>();
        if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>)
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<int32_t> v = QV.Get<int32_t>();
                Duplicate(v, (int32_t)0, N);
                count_maxv = 0;
                int offset = i;
                for (int j = 0; j < row; j ++, offset += col)
                {
                    T val = inputGm.GetValue(offset);
                    uint8_t val_uint8 = val;
                    v.SetValue(val_uint8, v.GetValue(val_uint8) + 1);
                    if (v.GetValue(val_uint8) > count_maxv || (v.GetValue(val_uint8) == count_maxv && maxv > val))
                    {
                        count_maxv = v.GetValue(val_uint8);
                        maxv = val;
                        idx = j;
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        else if constexpr (std::is_same_v<T, int64_t>)
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<T> k = QK.Get<T>();
                LocalTensor<int32_t> v = QV.Get<int32_t>();
                count_zero = 0;
                count_maxv = 0;
                Duplicate(v, (int32_t)0, N);
                Cast(k, v, RoundMode::CAST_NONE, N);
                int offset = i;
                for (int j = 0; j < row; j ++, offset += col)
                {
                    T val = inputGm.GetValue(offset);
                    if (val == 0)
                    {
                        count_zero ++;
                        if (count_zero > count_maxv || (count_zero == count_maxv && maxv > 0))
                        {
                            count_maxv = count_zero;
                            maxv = 0;
                            idx = j;
                        }
                    }
                    else
                    {
                        int t = (val % N + N) % N;
                        while(k.GetValue(t) != 0 && k.GetValue(t) != val)
                        {
                            t ++;
                            if (t == N) t = 0;
                        }
                        k.SetValue(t, val);
                        v.SetValue(t, v.GetValue(t) + 1);
                        if (v.GetValue(t) > count_maxv || (v.GetValue(t) == count_maxv && maxv > val))
                        {
                            count_maxv = v.GetValue(t);
                            maxv = val;
                            idx = j;
                        }
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        else if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>)
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<T> k = QK.Get<T>();
                LocalTensor<int32_t> v = QV.Get<int32_t>();
                count_zero = 0;
                count_maxv = 0;
                Duplicate(k, (T)0, N);
                Duplicate(v, (int32_t)0, N);
                int offset = i;
                for (int j = 0; j < row; j ++, offset += col)
                {
                    float val = inputGm.GetValue(offset);
                    int val_int = reinterpret_cast<int&>(val);
                    int t = (val_int % N + N) % N;
                    while((float)k.GetValue(t) != 0 && (float)k.GetValue(t) != val)
                    {
                        t ++;
                        if (t == N) t = 0;
                    }
                    k.SetValue(t, val);
                    v.SetValue(t, v.GetValue(t) + 1);
                    if (v.GetValue(t) > count_maxv || (v.GetValue(t) == count_maxv && (float)maxv > val))
                    {
                        count_maxv = v.GetValue(t);
                        maxv = val;
                        idx = j;
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        else
        {
            for (int i = 0; i < processNum; i ++)
            {
                LocalTensor<T> k = QK.Get<T>();
                LocalTensor<int32_t> v = QV.Get<int32_t>();
                count_zero = 0;
                count_maxv = 0;
                Duplicate(k, (T)0, N);
                Duplicate(v, (int32_t)0, N);
                int offset = i;
                for (int j = 0; j < row; j ++, offset += col)
                {
                    T val = inputGm.GetValue(offset);
                    if (val == 0)
                    {
                        count_zero ++;
                        if (count_zero > count_maxv || (count_zero == count_maxv && maxv > 0))
                        {
                            count_maxv = count_zero;
                            maxv = 0;
                            idx = j;
                        }
                    }
                    else
                    {
                        int val_int = (int)val;
                        int t = (val_int % N + N) % N;
                        while(k.GetValue(t) != 0 && k.GetValue(t) != val)
                        {
                            t ++;
                            if (t == N) t = 0;
                        }
                        k.SetValue(t, val);
                        v.SetValue(t, v.GetValue(t) + 1);
                        if (v.GetValue(t) > count_maxv || (v.GetValue(t) == count_maxv && maxv > val))
                        {
                            count_maxv = v.GetValue(t);
                            maxv = val;
                            idx = j;
                        }
                    }
                }
                out_val.SetValue(i, maxv);
                out_idx.SetValue(i, idx);
            }
        }
        DataCopyExtParams copyParamsVal{1, (uint32_t)(processNum * sizeof(T)), 0, 0, 0};
        DataCopyExtParams copyParamsIdx{1, (uint32_t)(processNum * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(valuesGm, out_val, copyParamsVal);
        DataCopyPad(indicesGm, out_idx, copyParamsIdx);
        Qout_val.FreeTensor(out_val);
        Qout_idx.FreeTensor(out_idx);
    }
private:
    GlobalTensor<T> inputGm, valuesGm;
    GlobalTensor<int64_t> indicesGm;
    TQue<QuePosition::VECOUT, 1> Qout_val, Qout_idx;
    TBuf<QuePosition::VECCALC> QK, QV;
    int N, row, col, processNum;
    int count_zero, count_maxv, idx;
    T maxv;
};

extern "C" __global__ __aicore__ void mode(GM_ADDR input, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    if (TILING_KEY_IS(0))
    {
        TPipe pipe;
        ModeKernel_0<DTYPE_INPUT> op;
        op.Init(input, values, indices, tiling_data.row, tiling_data.col, tiling_data.bigCoreNum, tiling_data.bigCoreProcessNum, tiling_data.smallCoreProcessNum, &pipe);
        op.Process();
    }
    else if (TILING_KEY_IS(1))
    {
        TPipe pipe;
        ModeKernel_1<DTYPE_INPUT> op;
        op.Init(input, values, indices, tiling_data.row, tiling_data.col, tiling_data.bigCoreNum, tiling_data.bigCoreProcessNum, tiling_data.smallCoreProcessNum, &pipe);
        op.Process();
    }
}