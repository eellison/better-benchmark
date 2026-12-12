class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 128][128, 1]cuda:0", primals_2: "i64[16384, 4][4, 1]cuda:0", gather: "f32[16384, 4][4, 1]cuda:0", tangents_1: "bf16[16384, 4][4, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_2: "f32[16384, 4][4, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        neg: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_2)
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather, [-1], True)
        add: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_1, 1e-06);  sum_1 = None
        div_1: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.div.Tensor(gather, add);  gather = None
        div_2: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_1, add);  div_1 = None
        mul: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg, div_2);  neg = div_2 = None
        div_3: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_2, add);  convert_element_type_2 = add = None
        sum_2: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul, [1], True);  mul = None
        expand: "f32[16384, 4][1, 0]cuda:0" = torch.ops.aten.expand.default(sum_2, [16384, 4]);  sum_2 = None
        add_1: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_3, expand);  div_3 = expand = None
        full_default: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.full.default([16384, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        scatter_add: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.scatter_add.default(full_default, -1, primals_2, add_1);  full_default = primals_2 = add_1 = None
        convert_element_type: "f32[16384, 128][128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        sigmoid: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type);  convert_element_type = None
        sub: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid)
        mul_1: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sigmoid, sub);  sigmoid = sub = None
        mul_2: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.mul.Tensor(scatter_add, mul_1);  scatter_add = mul_1 = None
        convert_element_type_3: "bf16[16384, 128][128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        return (convert_element_type_3, None)
