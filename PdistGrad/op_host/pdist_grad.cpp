
#include "pdist_grad_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#define TILING_0 0
#define TILING_1 1


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  PdistGradTilingData tiling;
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  auto num_cores = ascendcPlatform.GetCoreNum();
  const gert::StorageShape* x1_shape = context->GetInputShape(1);
  const float *p = context->GetAttrs()->GetFloat(0);
  int n = x1_shape->GetStorageShape().GetDim(0);
  int m = x1_shape->GetStorageShape().GetDim(1);
  if (n % 2 == 0)
  {
    int batch_sz = n / 2;
    int useCoreNum = (batch_sz < num_cores) ? batch_sz : num_cores;
    int bigCoreNum = batch_sz % useCoreNum;
    int smallCoreProcessNum = batch_sz / useCoreNum;
    int bigCoreProcessNum = (bigCoreNum == 0) ? smallCoreProcessNum : smallCoreProcessNum + 1;
    tiling.set_n(n);
    tiling.set_m(m);
    tiling.set_p(*p);
    tiling.set_bigCoreNum(bigCoreNum);
    tiling.set_bigCoreProcessNum(bigCoreProcessNum);
    tiling.set_smallCoreProcessNum(smallCoreProcessNum);
    context->SetTilingKey(TILING_0);
    context->SetBlockDim(useCoreNum);
  }
  else
  {
    int batch_sz = (n - 1) / 2;
    if (batch_sz == 0)
      batch_sz = 1;
    int useCoreNum = (batch_sz < num_cores) ? batch_sz : num_cores;
    int bigCoreNum = batch_sz % useCoreNum;
    int smallCoreProcessNum = batch_sz / useCoreNum;
    int bigCoreProcessNum = (bigCoreNum == 0) ? smallCoreProcessNum : smallCoreProcessNum + 1;
    tiling.set_n(n);
    tiling.set_m(m);
    tiling.set_p(*p);
    tiling.set_bigCoreNum(bigCoreNum);
    tiling.set_bigCoreProcessNum(bigCoreProcessNum);
    tiling.set_smallCoreProcessNum(smallCoreProcessNum);
    context->SetTilingKey(TILING_1);
    context->SetBlockDim(useCoreNum);
  }
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(1);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class PdistGrad : public OpDef {
public:
    explicit PdistGrad(const char* name) : OpDef(name)
    {
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pdist")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("p").Float();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(PdistGrad);
}
