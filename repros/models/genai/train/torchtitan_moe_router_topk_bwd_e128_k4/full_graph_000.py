class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 128][128, 1]cuda:0", primals_2: "i64[16384, 4][4, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 128][128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        sigmoid: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type);  convert_element_type = None
        gather: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.gather.default(sigmoid, -1, primals_2);  sigmoid = None
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather, [-1], True)
        add: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_1, 1e-06);  sum_1 = None
        div: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.div.Tensor(gather, add);  add = None
        convert_element_type_1: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        return (convert_element_type_1, primals_1, primals_2, gather)
