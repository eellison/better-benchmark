class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 151936][151936, 1]cuda:0", amax: "f32[16384, 1][1, 1]cuda:0", log: "f32[16384, 1][1, 1]cuda:0", unsqueeze: "i64[16384, 1][1, 1]cuda:0", tangents_1: "f32[][]cuda:0"):
        # No stacktrace found for following nodes
        mul_2: "f32[][]cuda:0" = torch.ops.aten.mul.Tensor(tangents_1, 0.01)
        expand: "f32[16384][0]cuda:0" = torch.ops.aten.expand.default(mul_2, [16384]);  mul_2 = None
        expand_1: "f32[16384][0]cuda:0" = torch.ops.aten.expand.default(tangents_1, [16384]);  tangents_1 = None
        neg_1: "f32[16384][1]cuda:0" = torch.ops.aten.neg.default(expand);  expand = None
        unsqueeze_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(neg_1, -1);  neg_1 = None
        expand_2: "f32[16384, 151936][1, 0]cuda:0" = torch.ops.aten.expand.default(unsqueeze_1, [16384, 151936]);  unsqueeze_1 = None
        convert_element_type: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        sub: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type, amax);  convert_element_type = amax = None
        sub_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(sub, log);  sub = log = None
        exp_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub_1)
        mul_3: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand_2, exp_1)
        mul_4: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand_2, sub_1);  expand_2 = sub_1 = None
        mul_5: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_4, exp_1);  mul_4 = None
        add_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_3, mul_5);  mul_3 = mul_5 = None
        unsqueeze_2: "f32[16384, 1][0, 1]cuda:0" = torch.ops.aten.unsqueeze.default(expand_1, 1);  expand_1 = None
        full_default: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.full.default([16384, 151936], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        scatter_add: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.scatter_add.default(full_default, -1, unsqueeze, unsqueeze_2);  full_default = unsqueeze = unsqueeze_2 = None
        add_2: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.add.Tensor(add_1, scatter_add);  add_1 = scatter_add = None
        sum_5: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(add_2, [-1], True)
        mul_6: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.mul.Tensor(exp_1, sum_5);  exp_1 = sum_5 = None
        sub_2: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(add_2, mul_6);  add_2 = mul_6 = None
        convert_element_type_1: "bf16[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sub_2, torch.bfloat16);  sub_2 = None
        return (convert_element_type_1, None)
