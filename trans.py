import json
import re
import xgboost as xgb
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxmltools.convert.xgboost.common as xgb_common

# --- 1. 核心修复：注入 JSON 解析补丁 (解决 [5E-1] 问题) ---
_original_json_loads = json.loads
def patched_json_loads(s, *args, **kwargs):
    if isinstance(s, str) and '"base_score":"[' in s:
        s = re.sub(r'\"base_score\":\"\[(.*?)]\"', r'"base_score":"\1"', s)
    return _original_json_loads(s, *args, **kwargs)
xgb_common.json.loads = patched_json_loads

# --- 2. 加载模型 ---
bst = xgb.Booster()
bst.load_model("xgb_model.json")
num_features = bst.num_features()
print(f"📊 检测到模型特征数: {num_features}")

# --- 3. 包装并补全缺失属性 (解决 AttributeError) ---
model = xgb.XGBClassifier()
model._Booster = bst

# 关键：根据你的任务设置类别数
# 如果是二分类设为 2；如果是多分类，请根据实际情况修改
model.n_classes_ = 2 

# 模拟标签编码器，防止转换器报错
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
le.classes_ = [0, 1] # 如果是二分类
model._le = le

# --- 4. 执行转换 ---
initial_type = [('float_input', FloatTensorType([None, num_features]))]

try:
    onnx_model = onnxmltools.convert_xgboost(
        model, 
        initial_types=initial_type, 
        target_opset=15
    )
    onnxmltools.utils.save_model(onnx_model, "xgb_model.onnx")
    print("✅ ONNX 转换成功: xgb_model.onnx")
except Exception as e:
    print(f"❌ 转换失败: {e}")
