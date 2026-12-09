class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 256][256, 1]cuda:0", primals_2: "i64[16384, 8][8, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 256][256, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        sigmoid: "f32[16384, 256][256, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type);  convert_element_type = None
        gather: "f32[16384, 8][8, 1]cuda:0" = torch.ops.aten.gather.default(sigmoid, -1, primals_2);  sigmoid = None
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather, [-1], True)
        add: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_1, 1e-06);  sum_1 = None
        div: "f32[16384, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(gather, add)
        convert_element_type_1: "bf16[16384, 8][8, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        div_1: "f32[16384, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(gather, add);  gather = None
        div_2: "f32[16384, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(div_1, add);  div_1 = None
        return (convert_element_type_1, primals_1, primals_2, add, div_2)
