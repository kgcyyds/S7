
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ModeTilingData)
  TILING_DATA_FIELD_DEF(int32_t, row);
  TILING_DATA_FIELD_DEF(int32_t, col);
  TILING_DATA_FIELD_DEF(int32_t, bigCoreNum);
  TILING_DATA_FIELD_DEF(int32_t, bigCoreProcessNum);
  TILING_DATA_FIELD_DEF(int32_t, smallCoreProcessNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Mode, ModeTilingData)
}
