class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "Sym(s68)", arg1_1: "f32[s68, 8][8, 1]cuda:0", arg2_1: "Sym(s10)", arg3_1: "bf16[s10, 2048][2048, 1]cuda:0", arg4_1: "Sym(s68)", arg5_1: "i64[s68, 8][8, 1]cuda:0"):
        # No stacktrace found for following nodes
        index: "bf16[s68, 8, 2048][16384, 2048, 1]cuda:0" = torch.ops.aten.index.Tensor(arg3_1, [arg5_1]);  arg3_1 = arg5_1 = None
        select: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 0)
        convert_element_type: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select, torch.float32);  select = None
        slice_3: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 0, 1)
        mul: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, slice_3);  convert_element_type = slice_3 = None
        select_1: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 1)
        convert_element_type_1: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_1, torch.float32);  select_1 = None
        slice_6: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 1, 2)
        mul_1: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, slice_6);  convert_element_type_1 = slice_6 = None
        add: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        select_2: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 2)
        convert_element_type_2: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_2, torch.float32);  select_2 = None
        slice_9: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 2, 3)
        mul_2: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, slice_9);  convert_element_type_2 = slice_9 = None
        add_1: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(add, mul_2);  add = mul_2 = None
        select_3: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 3)
        convert_element_type_3: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_3, torch.float32);  select_3 = None
        slice_12: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 3, 4)
        mul_3: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, slice_12);  convert_element_type_3 = slice_12 = None
        add_2: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(add_1, mul_3);  add_1 = mul_3 = None
        select_4: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 4)
        convert_element_type_4: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_4, torch.float32);  select_4 = None
        slice_15: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 4, 5)
        mul_4: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, slice_15);  convert_element_type_4 = slice_15 = None
        add_3: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(add_2, mul_4);  add_2 = mul_4 = None
        select_5: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 5)
        convert_element_type_5: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_5, torch.float32);  select_5 = None
        slice_18: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 5, 6)
        mul_5: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_5, slice_18);  convert_element_type_5 = slice_18 = None
        add_4: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(add_3, mul_5);  add_3 = mul_5 = None
        select_6: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 6)
        convert_element_type_6: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_6, torch.float32);  select_6 = None
        slice_21: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 6, 7)
        mul_6: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, slice_21);  convert_element_type_6 = slice_21 = None
        add_5: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(add_4, mul_6);  add_4 = mul_6 = None
        select_7: "bf16[s68, 2048][16384, 1]cuda:0" = torch.ops.aten.select.int(index, 1, 7);  index = None
        convert_element_type_7: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_7, torch.float32);  select_7 = None
        slice_24: "f32[s68, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(arg1_1, 1, 7, 8);  arg1_1 = None
        mul_7: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_7, slice_24);  convert_element_type_7 = slice_24 = None
        add_6: "f32[s68, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(add_5, mul_7);  add_5 = mul_7 = None
        convert_element_type_8: "bf16[s68, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_6, torch.bfloat16);  add_6 = None
        return (convert_element_type_8,)
