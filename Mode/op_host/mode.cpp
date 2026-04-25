
#include "mode_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#define TILING_0 0
#define TILING_1 1

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  ModeTilingData tiling;
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  auto num_cores = ascendcPlatform.GetCoreNum();
  const gert::StorageShape* x1_shape = context->GetInputShape(0);
  const int64_t *dim = context->GetAttrs()->GetInt(0);
  int batch_sz, useCoreNum;
  if (x1_shape->GetStorageShape().GetDimNum() > 1)
  {
    if (*dim == -1 || *dim == 1)
      batch_sz = x1_shape->GetStorageShape().GetDim(0);
    else
      batch_sz = x1_shape->GetStorageShape().GetDim(1);
    useCoreNum = (batch_sz < num_cores) ? batch_sz : num_cores;
    int bigCoreNum = batch_sz % useCoreNum;
    int smallCoreProcessNum = batch_sz / useCoreNum;
    int bigCoreProcessNum = (bigCoreNum == 0) ? smallCoreProcessNum : smallCoreProcessNum + 1;
    tiling.set_row(x1_shape->GetStorageShape().GetDim(0));
    tiling.set_col(x1_shape->GetStorageShape().GetDim(1));
    tiling.set_bigCoreNum(bigCoreNum);
    tiling.set_bigCoreProcessNum(bigCoreProcessNum);
    tiling.set_smallCoreProcessNum(smallCoreProcessNum);
    if (*dim == -1 || *dim == 1)
      context->SetTilingKey(TILING_1);
    else
      context->SetTilingKey(TILING_0);
  }
  else
  {
    batch_sz = 1;
    useCoreNum = (batch_sz < num_cores) ? batch_sz : num_cores;
    int bigCoreNum = batch_sz % useCoreNum;
    int smallCoreProcessNum = batch_sz / useCoreNum;
    int bigCoreProcessNum = (bigCoreNum == 0) ? smallCoreProcessNum : smallCoreProcessNum + 1;
    tiling.set_row(1);
    tiling.set_col(x1_shape->GetStorageShape().GetDim(0));
    tiling.set_bigCoreNum(bigCoreNum);
    tiling.set_bigCoreProcessNum(bigCoreProcessNum);
    tiling.set_smallCoreProcessNum(smallCoreProcessNum);
    context->SetTilingKey(TILING_1);
  }
  context->SetBlockDim(useCoreNum);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* value_shape = context->GetOutputShape(0);
    gert::Shape* indice_shape = context->GetOutputShape(1);
    const int64_t *dim = context->GetAttrs()->GetInt(0);
    const bool *keepdim = context->GetAttrs()->GetBool(1);
    if (*keepdim == true)
    {
      *value_shape = *x1_shape;
      *indice_shape = *x1_shape;
      if (*dim == -1 || *dim == 1)
        value_shape->SetDim(1, 1), indice_shape->SetDim(1, 1);
      else
        value_shape->SetDim(0, 1), indice_shape->SetDim(0, 1);
    }
    else
    {
      value_shape->SetDimNum(1);
      indice_shape->SetDimNum(1);
      if (*dim == -1 || *dim == 1)
        value_shape->SetDim(0, x1_shape->GetDim(0)), indice_shape->SetDim(0, x1_shape->GetDim(0));
      else
        value_shape->SetDim(0, x1_shape->GetDim(1)), indice_shape->SetDim(0, x1_shape->GetDim(1));
    }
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
class Mode : public OpDef {
public:
    explicit Mode(const char* name) : OpDef(name)
    {
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8, ge::DT_INT64, ge::DT_INT16, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("values")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8, ge::DT_INT64, ge::DT_INT16, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("dim").AttrType(OPTIONAL).Int(-1);
        this->Attr("keepdim").AttrType(OPTIONAL).Bool(false);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(Mode);
}
