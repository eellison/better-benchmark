class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "bf16[10240, 1, 4][4, 4, 1]cuda:0", primals_3: "bf16[16384, 10240][10240, 1]cuda:0", clamp_min: "i64[16384][1]cuda:0", unsqueeze: "b8[16384, 1][1, 1]cuda:0", clamp_min_1: "i64[16384][1]cuda:0", unsqueeze_1: "b8[16384, 1][1, 1]cuda:0", clamp_min_2: "i64[16384][1]cuda:0", unsqueeze_2: "b8[16384, 1][1, 1]cuda:0", clamp_min_3: "i64[16384][1]cuda:0", unsqueeze_3: "b8[16384, 1][1, 1]cuda:0", tangents_1: "bf16[16384, 10240][10240, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_11: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32)
        index: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(primals_3, [clamp_min])
        convert_element_type: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index, torch.float32);  index = None
        mul: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, unsqueeze);  convert_element_type = None
        select: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select.int(primals_2, 1, 0);  primals_2 = None
        select_1: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select, 1, 0)
        convert_element_type_1: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_1, torch.float32);  select_1 = None
        mul_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, convert_element_type_1)
        index_1: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(primals_3, [clamp_min_1])
        convert_element_type_2: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index_1, torch.float32);  index_1 = None
        mul_2: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, unsqueeze_1);  convert_element_type_2 = None
        select_3: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select, 1, 1)
        convert_element_type_3: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_3, torch.float32);  select_3 = None
        mul_3: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, convert_element_type_3)
        add: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_1, mul_3);  mul_1 = mul_3 = None
        index_2: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(primals_3, [clamp_min_2])
        convert_element_type_4: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index_2, torch.float32);  index_2 = None
        mul_4: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, unsqueeze_2);  convert_element_type_4 = None
        select_5: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select, 1, 2)
        convert_element_type_5: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_5, torch.float32);  select_5 = None
        mul_5: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_4, convert_element_type_5)
        add_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(add, mul_5);  add = mul_5 = None
        index_3: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(primals_3, [clamp_min_3]);  primals_3 = None
        convert_element_type_6: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index_3, torch.float32);  index_3 = None
        mul_6: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, unsqueeze_3);  convert_element_type_6 = None
        select_7: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select, 1, 3);  select = None
        convert_element_type_7: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_7, torch.float32);  select_7 = None
        mul_7: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_6, convert_element_type_7)
        add_2: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(add_1, mul_7);  add_1 = mul_7 = None
        convert_element_type_8: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        convert_element_type_12: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_8, torch.float32);  convert_element_type_8 = None
        sigmoid: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type_12)
        mul_8: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_11, sigmoid);  convert_element_type_11 = None
        sub_4: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid);  sigmoid = None
        mul_9: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_12, sub_4);  convert_element_type_12 = sub_4 = None
        add_5: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_9, 1);  mul_9 = None
        mul_10: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_8, add_5);  mul_8 = add_5 = None
        convert_element_type_13: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_10, torch.bfloat16);  mul_10 = None
        convert_element_type_14: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_13, torch.float32);  convert_element_type_13 = None
        mul_11: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, mul_6);  mul_6 = None
        mul_12: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, convert_element_type_7);  convert_element_type_7 = None
        sum_1: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_11, [0], True);  mul_11 = None
        view: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_1, [10240]);  sum_1 = None
        convert_element_type_15: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view, torch.bfloat16);  view = None
        full_default: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.full.default([10240, 4], 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        select_scatter: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default, convert_element_type_15, 1, 3);  convert_element_type_15 = None
        full_default_1: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.full.default([10240, 1, 4], 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        select_scatter_1: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default_1, select_scatter, 1, 0);  select_scatter = None
        mul_13: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_3);  mul_12 = unsqueeze_3 = None
        convert_element_type_16: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_13, torch.bfloat16);  mul_13 = None
        full_default_2: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.full.default([16384, 10240], 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index_put: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index_put.default(full_default_2, [clamp_min_3], convert_element_type_16, True);  clamp_min_3 = convert_element_type_16 = None
        mul_14: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, mul_4);  mul_4 = None
        mul_15: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, convert_element_type_5);  convert_element_type_5 = None
        sum_2: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_14, [0], True);  mul_14 = None
        view_1: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_2, [10240]);  sum_2 = None
        convert_element_type_17: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.bfloat16);  view_1 = None
        select_scatter_2: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default, convert_element_type_17, 1, 2);  convert_element_type_17 = None
        select_scatter_3: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default_1, select_scatter_2, 1, 0);  select_scatter_2 = None
        add_6: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(select_scatter_1, select_scatter_3);  select_scatter_1 = select_scatter_3 = None
        mul_16: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_2);  mul_15 = unsqueeze_2 = None
        convert_element_type_18: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_16, torch.bfloat16);  mul_16 = None
        index_put_1: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index_put.default(full_default_2, [clamp_min_2], convert_element_type_18, True);  clamp_min_2 = convert_element_type_18 = None
        add_7: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(index_put, index_put_1);  index_put = index_put_1 = None
        mul_17: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, mul_2);  mul_2 = None
        mul_18: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, convert_element_type_3);  convert_element_type_3 = None
        sum_3: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_17, [0], True);  mul_17 = None
        view_2: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_3, [10240]);  sum_3 = None
        convert_element_type_19: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view_2, torch.bfloat16);  view_2 = None
        select_scatter_4: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default, convert_element_type_19, 1, 1);  convert_element_type_19 = None
        select_scatter_5: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default_1, select_scatter_4, 1, 0);  select_scatter_4 = None
        add_8: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(add_6, select_scatter_5);  add_6 = select_scatter_5 = None
        mul_19: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_1);  mul_18 = unsqueeze_1 = None
        convert_element_type_20: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_19, torch.bfloat16);  mul_19 = None
        index_put_2: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index_put.default(full_default_2, [clamp_min_1], convert_element_type_20, True);  clamp_min_1 = convert_element_type_20 = None
        add_9: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(add_7, index_put_2);  add_7 = index_put_2 = None
        mul_20: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, mul);  mul = None
        mul_21: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_14, convert_element_type_1);  convert_element_type_14 = convert_element_type_1 = None
        sum_4: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_20, [0], True);  mul_20 = None
        view_3: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_4, [10240]);  sum_4 = None
        convert_element_type_21: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view_3, torch.bfloat16);  view_3 = None
        select_scatter_6: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default, convert_element_type_21, 1, 0);  full_default = convert_element_type_21 = None
        select_scatter_7: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.select_scatter.default(full_default_1, select_scatter_6, 1, 0);  full_default_1 = select_scatter_6 = None
        add_10: "bf16[10240, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(add_8, select_scatter_7);  add_8 = select_scatter_7 = None
        mul_22: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_21, unsqueeze);  mul_21 = unsqueeze = None
        convert_element_type_22: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_22, torch.bfloat16);  mul_22 = None
        index_put_3: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index_put.default(full_default_2, [clamp_min], convert_element_type_22, True);  full_default_2 = clamp_min = convert_element_type_22 = None
        add_11: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(add_9, index_put_3);  add_9 = index_put_3 = None
        return (tangents_1, add_10, add_11, None)
