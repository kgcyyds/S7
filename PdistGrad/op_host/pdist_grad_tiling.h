
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(PdistGradTilingData)
  TILING_DATA_FIELD_DEF(int32_t, n);
  TILING_DATA_FIELD_DEF(int32_t, m);
  TILING_DATA_FIELD_DEF(float, p);
  TILING_DATA_FIELD_DEF(int32_t, bigCoreNum);
  TILING_DATA_FIELD_DEF(int32_t, bigCoreProcessNum);
  TILING_DATA_FIELD_DEF(int32_t, smallCoreProcessNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(PdistGrad, PdistGradTilingData)
}
