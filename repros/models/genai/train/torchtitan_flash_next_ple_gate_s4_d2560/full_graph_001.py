class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 10240][10240, 1]cuda:0", primals_2: "bf16[10240][1]cuda:0", primals_3: "bf16[16384, 10240][10240, 1]cuda:0", primals_4: "bf16[10240][1]cuda:0", primals_5: "bf16[16384, 2560][2560, 1]cuda:0", primals_6: "bf16[10240][1]cuda:0", rsqrt: "f32[16384, 4, 1][4, 1, 1]cuda:0", rsqrt_1: "f32[16384, 4, 1][4, 1, 1]cuda:0", mul_5: "bf16[16384, 4][4, 1]cuda:0", view_6: "bf16[16384, 10240][10240, 1]cuda:0", rsqrt_2: "f32[16384, 4, 1][4, 1, 1]cuda:0", tangents_1: "bf16[16384, 10240][10240, 1]cuda:0", tangents_2: "bf16[16384, 10240][10240, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_9: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_2, torch.float32);  tangents_2 = None
        view_7: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(view_6, [16384, 4, 2560]);  view_6 = None
        convert_element_type_6: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_7, torch.float32);  view_7 = None
        mul_8: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, rsqrt_2);  convert_element_type_6 = None
        view_8: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul_8, [16384, 10240])
        mul_10: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_9, view_8);  view_8 = None
        convert_element_type_7: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_6, torch.float32);  primals_6 = None
        add_5: "f32[10240][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_7, 1);  convert_element_type_7 = None
        mul_11: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_9, add_5);  convert_element_type_9 = add_5 = None
        sum_2: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_10, [0], True);  mul_10 = None
        view_9: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_2, [10240]);  sum_2 = None
        convert_element_type_10: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view_9, torch.bfloat16);  view_9 = None
        view_10: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(mul_11, [16384, 4, 2560]);  mul_11 = None
        mul_13: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_8, view_10)
        sum_3: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_13, [2], True);  mul_13 = None
        div: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_8, 2560);  mul_8 = None
        mul_14: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_3);  div = sum_3 = None
        sub: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.sub.Tensor(view_10, mul_14);  view_10 = mul_14 = None
        mul_15: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub, rsqrt_2);  sub = rsqrt_2 = None
        convert_element_type_11: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_15, torch.bfloat16);  mul_15 = None
        view_11: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_11, [16384, 10240]);  convert_element_type_11 = None
        add_6: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(tangents_1, view_11);  tangents_1 = view_11 = None
        view_12: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(add_6, [16384, 4, 2560]);  add_6 = None
        abs_1: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.abs.default(mul_5)
        clamp_min: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.clamp_min.default(abs_1, 1e-06)
        sqrt: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.sqrt.default(clamp_min);  clamp_min = None
        sign: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.sign.default(mul_5)
        mul_6: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(sqrt, sign)
        sigmoid: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.sigmoid.default(mul_6);  mul_6 = None
        unsqueeze: "bf16[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sigmoid, -1)
        mul_16: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_12, unsqueeze);  unsqueeze = None
        unsqueeze_1: "bf16[16384, 1, 2560][2560, 2560, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_5, -2);  primals_5 = None
        mul_17: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_12, unsqueeze_1);  view_12 = unsqueeze_1 = None
        sum_4: "bf16[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_17, [2], True);  mul_17 = None
        sum_5: "bf16[16384, 1, 2560][2560, 2560, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_16, [1], True);  mul_16 = None
        squeeze: "bf16[16384, 2560][2560, 1]cuda:0" = torch.ops.aten.squeeze.dim(sum_5, -2);  sum_5 = None
        squeeze_1: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.squeeze.dim(sum_4, -1);  sum_4 = None
        convert_element_type_12: "f32[16384, 4][4, 1]cuda:0" = torch.ops.prims.convert_element_type.default(squeeze_1, torch.float32);  squeeze_1 = None
        convert_element_type_13: "f32[16384, 4][4, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sigmoid, torch.float32);  sigmoid = None
        sub_1: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, convert_element_type_13)
        mul_18: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_13, sub_1);  convert_element_type_13 = sub_1 = None
        mul_19: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_12, mul_18);  convert_element_type_12 = mul_18 = None
        convert_element_type_14: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_19, torch.bfloat16);  mul_19 = None
        mul_21: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, sign);  convert_element_type_14 = sign = None
        mul_22: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Scalar(sqrt, 2);  sqrt = None
        div_1: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_21, mul_22);  mul_21 = mul_22 = None
        gt: "b8[16384, 4][4, 1]cuda:0" = torch.ops.aten.gt.Scalar(abs_1, 1e-06);  abs_1 = None
        full_default_1: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.where.self(gt, div_1, full_default_1);  gt = div_1 = full_default_1 = None
        convert_element_type_15: "f32[16384, 4][4, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_5, torch.float32);  mul_5 = None
        sign_1: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.sign.default(convert_element_type_15);  convert_element_type_15 = None
        convert_element_type_16: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sign_1, torch.bfloat16);  sign_1 = None
        mul_23: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(where, convert_element_type_16);  where = convert_element_type_16 = None
        mul_24: "bf16[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_23, 0.01976423537605237);  mul_23 = None
        unsqueeze_2: "bf16[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(mul_24, -1);  mul_24 = None
        expand: "bf16[16384, 4, 2560][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(unsqueeze_2, [16384, 4, 2560]);  unsqueeze_2 = None
        view: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(primals_1, [16384, 4, 2560]);  primals_1 = None
        convert_element_type: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        mul: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        view_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul, [16384, 10240])
        convert_element_type_1: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32);  primals_2 = None
        add_1: "f32[10240][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_1, 1);  convert_element_type_1 = None
        mul_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_1, add_1)
        convert_element_type_2: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        view_2: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_2, [16384, 4, 2560]);  convert_element_type_2 = None
        mul_25: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, view_2);  view_2 = None
        view_3: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(primals_3, [16384, 4, 2560]);  primals_3 = None
        convert_element_type_3: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_3, torch.float32);  view_3 = None
        mul_2: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, rsqrt_1);  convert_element_type_3 = None
        view_4: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul_2, [16384, 10240])
        convert_element_type_4: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_4, torch.float32);  primals_4 = None
        add_3: "f32[10240][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_4, 1);  convert_element_type_4 = None
        mul_3: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_4, add_3)
        convert_element_type_5: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        view_5: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_5, [16384, 4, 2560]);  convert_element_type_5 = None
        mul_26: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, view_5);  expand = view_5 = None
        view_13: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul_25, [16384, 10240]);  mul_25 = None
        convert_element_type_17: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_13, torch.float32);  view_13 = None
        mul_27: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_17, view_4);  view_4 = None
        mul_28: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_17, add_3);  convert_element_type_17 = add_3 = None
        sum_6: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_27, [0], True);  mul_27 = None
        view_14: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_6, [10240]);  sum_6 = None
        convert_element_type_18: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view_14, torch.bfloat16);  view_14 = None
        view_15: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(mul_28, [16384, 4, 2560]);  mul_28 = None
        mul_30: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, view_15)
        sum_7: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_30, [2], True);  mul_30 = None
        div_2: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_2, 2560);  mul_2 = None
        mul_31: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_2, sum_7);  div_2 = sum_7 = None
        sub_2: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.sub.Tensor(view_15, mul_31);  view_15 = mul_31 = None
        mul_32: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_1);  sub_2 = rsqrt_1 = None
        convert_element_type_19: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_32, torch.bfloat16);  mul_32 = None
        view_16: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_19, [16384, 10240]);  convert_element_type_19 = None
        view_17: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul_26, [16384, 10240]);  mul_26 = None
        convert_element_type_20: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_17, torch.float32);  view_17 = None
        mul_33: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_20, view_1);  view_1 = None
        mul_34: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_20, add_1);  convert_element_type_20 = add_1 = None
        sum_8: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_33, [0], True);  mul_33 = None
        view_18: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_8, [10240]);  sum_8 = None
        convert_element_type_21: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view_18, torch.bfloat16);  view_18 = None
        view_19: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(mul_34, [16384, 4, 2560]);  mul_34 = None
        mul_36: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, view_19)
        sum_9: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_36, [2], True);  mul_36 = None
        div_3: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.div.Tensor(mul, 2560);  mul = None
        mul_37: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_3, sum_9);  div_3 = sum_9 = None
        sub_3: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.sub.Tensor(view_19, mul_37);  view_19 = mul_37 = None
        mul_38: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_3, rsqrt);  sub_3 = rsqrt = None
        convert_element_type_22: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_38, torch.bfloat16);  mul_38 = None
        view_20: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_22, [16384, 10240]);  convert_element_type_22 = None
        return (view_20, convert_element_type_21, view_16, convert_element_type_18, squeeze, convert_element_type_10)
