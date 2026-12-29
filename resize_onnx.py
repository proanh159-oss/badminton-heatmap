"""Đổi kích thước vào của cnn.onnx (mạng toàn tích chập, không cần train lại): 512x288 -> 448x256."""
import onnx
from onnx import helper

W, H = 448, 256
m = onnx.load("cnn.onnx")
dims = m.graph.input[0].type.tensor_type.shape.dim
dims[2].dim_value, dims[3].dim_value = H, W
m.graph.initializer.append(helper.make_tensor("x2", onnx.TensorProto.FLOAT, [4], [1, 1, 2, 2]))
for n in m.graph.node:                                      # phóng to gấp đôi thay cho cỡ cố định 512x288
    if n.op_type == "Resize":
        data = n.input[0]
        del n.input[:]
        n.input.extend([data, "", "x2"])
del m.graph.value_info[:]                                   # bỏ kích thước trung gian cũ
out = m.graph.output[0].type.tensor_type.shape.dim
out[2].dim_value, out[3].dim_value = H // 4, W // 4
onnx.save(m, "cnn448.onnx")
print("Da tao cnn448.onnx")
