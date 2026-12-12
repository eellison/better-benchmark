class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[64][1]cuda:0", primals_2: "f32[16384, 64][64, 1]cuda:0", primals_3: "bf16[16384, 64, 64][4096, 64, 1]cuda:0", tangents_1: "bf16[16384, 64, 64][4096, 64, 1]cuda:0"):
        # No stacktrace found for following nodes
        mul_1: "bf16[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(tangents_1, primals_3);  primals_3 = None
        view: "f32[1, 64][64, 1]cuda:0" = torch.ops.aten.reshape.default(primals_1, [1, -1]);  primals_1 = None
        sub: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.sub.Tensor(primals_2, view);  primals_2 = view = None
        sigmoid: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.sigmoid.default(sub);  sub = None
        unsqueeze: "f32[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sigmoid, -1)
        convert_element_type: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(unsqueeze, torch.bfloat16);  unsqueeze = None
        mul_2: "bf16[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(tangents_1, convert_element_type);  tangents_1 = convert_element_type = None
        sum_1: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_1, [2], True);  mul_1 = None
        convert_element_type_1: "f32[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_1, torch.float32);  sum_1 = None
        squeeze: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.squeeze.dim(convert_element_type_1, -1);  convert_element_type_1 = None
        sub_1: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid)
        mul_3: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.mul.Tensor(sigmoid, sub_1);  sigmoid = sub_1 = None
        mul_4: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.mul.Tensor(squeeze, mul_3);  squeeze = mul_3 = None
        neg: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.neg.default(mul_4)
        sum_2: "f32[1, 64][64, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(neg, [0], True);  neg = None
        view_1: "f32[64][1]cuda:0" = torch.ops.aten.reshape.default(sum_2, [64]);  sum_2 = None
        return (view_1, mul_4, mul_2)
