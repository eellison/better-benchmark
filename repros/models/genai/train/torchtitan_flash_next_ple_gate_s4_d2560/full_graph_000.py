class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 10240][10240, 1]cuda:0", primals_2: "bf16[10240][1]cuda:0", primals_3: "bf16[16384, 10240][10240, 1]cuda:0", primals_4: "bf16[10240][1]cuda:0", primals_5: "bf16[16384, 2560][2560, 1]cuda:0", primals_6: "bf16[10240][1]cuda:0"):
        # No stacktrace found for following nodes
        view: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(primals_1, [16384, 4, 2560])
        convert_element_type: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        pow_1: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        view_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul, [16384, 10240]);  mul = None
        convert_element_type_1: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32)
        add_1: "f32[10240][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_1, 1);  convert_element_type_1 = None
        mul_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_1, add_1);  view_1 = add_1 = None
        convert_element_type_2: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        view_2: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_2, [16384, 4, 2560]);  convert_element_type_2 = None
        view_3: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(primals_3, [16384, 4, 2560])
        convert_element_type_3: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_3, torch.float32);  view_3 = None
        pow_2: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_3, 2)
        mean_1: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_2, [2], True);  pow_2 = None
        add_2: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean_1, 1e-06);  mean_1 = None
        rsqrt_1: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul_2: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, rsqrt_1);  convert_element_type_3 = None
        view_4: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul_2, [16384, 10240]);  mul_2 = None
        convert_element_type_4: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_4, torch.float32)
        add_3: "f32[10240][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_4, 1);  convert_element_type_4 = None
        mul_3: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_4, add_3);  view_4 = add_3 = None
        convert_element_type_5: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        view_5: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_5, [16384, 4, 2560]);  convert_element_type_5 = None
        mul_4: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_2, view_5);  view_2 = view_5 = None
        sum_1: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_4, [-1]);  mul_4 = None
        mul_5: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(sum_1, 0.01976423537605237);  sum_1 = None
        abs_1: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.abs.default(mul_5)
        clamp_min: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.clamp_min.default(abs_1, 1e-06);  abs_1 = None
        sqrt: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.sqrt.default(clamp_min);  clamp_min = None
        sign: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.sign.default(mul_5)
        mul_6: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(sqrt, sign);  sqrt = sign = None
        sigmoid: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.sigmoid.default(mul_6);  mul_6 = None
        unsqueeze: "bf16[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sigmoid, -1);  sigmoid = None
        unsqueeze_1: "bf16[16384, 1, 2560][2560, 2560, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_5, -2)
        mul_7: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        view_6: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul_7, [16384, 10240]);  mul_7 = None
        view_7: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(view_6, [16384, 4, 2560])
        convert_element_type_6: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_7, torch.float32);  view_7 = None
        pow_3: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_6, 2)
        mean_2: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_3, [2], True);  pow_3 = None
        add_4: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean_2, 1e-06);  mean_2 = None
        rsqrt_2: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        mul_8: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, rsqrt_2);  convert_element_type_6 = None
        view_8: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul_8, [16384, 10240]);  mul_8 = None
        convert_element_type_7: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_6, torch.float32)
        add_5: "f32[10240][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_7, 1);  convert_element_type_7 = None
        mul_9: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_8, add_5);  view_8 = add_5 = None
        convert_element_type_8: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_9, torch.bfloat16);  mul_9 = None
        return (view_6, convert_element_type_8, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, rsqrt, rsqrt_1, mul_5, view_6, rsqrt_2)
