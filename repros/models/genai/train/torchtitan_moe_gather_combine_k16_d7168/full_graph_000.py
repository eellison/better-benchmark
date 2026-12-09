class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[16384, 16][16, 1]cuda:0", primals_2: "bf16[262144, 7168][7168, 1]cuda:0", primals_3: "f32[16384, 16][16, 1]cuda:0"):
        # No stacktrace found for following nodes
        view: "i64[262144][1]cuda:0" = torch.ops.aten.reshape.default(primals_1, [262144]);  primals_1 = None
        index: "bf16[262144, 7168][7168, 1]cuda:0" = torch.ops.aten.index.Tensor(primals_2, [view])
        view_1: "bf16[16384, 16, 7168][114688, 7168, 1]cuda:0" = torch.ops.aten.reshape.default(index, [16384, 16, 7168]);  index = None
        convert_element_type: "f32[16384, 16, 7168][114688, 7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        unsqueeze: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_3, 2)
        mul: "f32[16384, 16, 7168][114688, 7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, unsqueeze);  convert_element_type = unsqueeze = None
        sum_1: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul, [1]);  mul = None
        convert_element_type_1: "bf16[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_1, torch.bfloat16);  sum_1 = None
        return (convert_element_type_1, primals_2, primals_3, view)
