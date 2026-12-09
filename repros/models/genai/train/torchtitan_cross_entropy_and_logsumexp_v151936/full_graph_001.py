class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 151936][151936, 1]cuda:0", add: "f32[16384][1]cuda:0", unsqueeze: "i64[16384, 1][1, 1]cuda:0", tangents_1: "f32[][]cuda:0"):
        # No stacktrace found for following nodes
        mul_1: "f32[][]cuda:0" = torch.ops.aten.mul.Tensor(tangents_1, 0.0001)
        expand: "f32[16384][0]cuda:0" = torch.ops.aten.expand.default(mul_1, [16384]);  mul_1 = None
        pow_2: "f32[16384][1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(add, 1.0)
        mul_2: "f32[16384][1]cuda:0" = torch.ops.aten.mul.Scalar(pow_2, 2.0);  pow_2 = None
        mul_3: "f32[16384][1]cuda:0" = torch.ops.aten.mul.Tensor(expand, mul_2);  expand = mul_2 = None
        expand_1: "f32[16384][0]cuda:0" = torch.ops.aten.expand.default(tangents_1, [16384]);  tangents_1 = None
        neg: "f32[16384][1]cuda:0" = torch.ops.aten.neg.default(expand_1)
        add_2: "f32[16384][1]cuda:0" = torch.ops.aten.add.Tensor(mul_3, expand_1);  mul_3 = expand_1 = None
        unsqueeze_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(neg, 1);  neg = None
        full_default_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.full.default([16384, 151936], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        scatter_add: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.scatter_add.default(full_default_1, -1, unsqueeze, unsqueeze_1);  full_default_1 = unsqueeze = unsqueeze_1 = None
        unsqueeze_2: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_2, -1);  add_2 = None
        unsqueeze_3: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add, -1);  add = None
        convert_element_type: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        sub_2: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type, unsqueeze_3);  convert_element_type = unsqueeze_3 = None
        exp_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub_2);  sub_2 = None
        mul_4: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.mul.Tensor(unsqueeze_2, exp_1);  unsqueeze_2 = exp_1 = None
        add_3: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.add.Tensor(scatter_add, mul_4);  scatter_add = mul_4 = None
        convert_element_type_1: "bf16[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_3, torch.bfloat16);  add_3 = None
        return (convert_element_type_1, None)
