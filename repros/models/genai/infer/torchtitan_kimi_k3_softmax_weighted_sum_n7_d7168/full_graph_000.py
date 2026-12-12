class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "Sym(s57)", arg1_1: "bf16[16384, s57, 7168][7168*s57, 7168, 1]cuda:0", arg2_1: "Sym(s69)", arg3_1: "f32[16384, s69][s69, 1]cuda:0"):
        # No stacktrace found for following nodes
        amax: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(arg3_1, [-1], True)
        sub: "f32[16384, s69][s69, 1]cuda:0" = torch.ops.aten.sub.Tensor(arg3_1, amax);  arg3_1 = amax = None
        exp: "f32[16384, s69][s69, 1]cuda:0" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[16384, s69][s69, 1]cuda:0" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        sub_1: "Sym(8 - s57)" = 8 - arg0_1
        constant_pad_nd: "f32[16384, -s57 + s69 + 8][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.constant_pad_nd.default(div, [0, sub_1], 0.0);  div = sub_1 = None
        slice_1: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 0, 1)
        select: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, 0)
        convert_element_type: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select, torch.float32);  select = None
        mul_2: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_1, convert_element_type);  slice_1 = convert_element_type = None
        slice_2: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 1, 2)
        sub_2: "Sym(s57 - 1)" = arg0_1 - 1;  arg0_1 = None
        sym_min: "Sym(Min(1, s57 - 1))" = torch.sym_min(sub_2, 1)
        select_1: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, sym_min);  sym_min = None
        convert_element_type_1: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_1, torch.float32);  select_1 = None
        mul_3: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_2, convert_element_type_1);  slice_2 = convert_element_type_1 = None
        add: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        slice_3: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 2, 3)
        sym_min_1: "Sym(Min(2, s57 - 1))" = torch.sym_min(sub_2, 2)
        select_2: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, sym_min_1);  sym_min_1 = None
        convert_element_type_2: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_2, torch.float32);  select_2 = None
        mul_4: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_3, convert_element_type_2);  slice_3 = convert_element_type_2 = None
        add_1: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(add, mul_4);  add = mul_4 = None
        slice_4: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 3, 4)
        sym_min_2: "Sym(Min(3, s57 - 1))" = torch.sym_min(sub_2, 3)
        select_3: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, sym_min_2);  sym_min_2 = None
        convert_element_type_3: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_3, torch.float32);  select_3 = None
        mul_5: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_4, convert_element_type_3);  slice_4 = convert_element_type_3 = None
        add_2: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(add_1, mul_5);  add_1 = mul_5 = None
        slice_5: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 4, 5)
        sym_min_3: "Sym(Min(4, s57 - 1))" = torch.sym_min(sub_2, 4)
        select_4: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, sym_min_3);  sym_min_3 = None
        convert_element_type_4: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_4, torch.float32);  select_4 = None
        mul_6: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_5, convert_element_type_4);  slice_5 = convert_element_type_4 = None
        add_3: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(add_2, mul_6);  add_2 = mul_6 = None
        slice_6: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 5, 6)
        sym_min_4: "Sym(Min(5, s57 - 1))" = torch.sym_min(sub_2, 5)
        select_5: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, sym_min_4);  sym_min_4 = None
        convert_element_type_5: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_5, torch.float32);  select_5 = None
        mul_7: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_6, convert_element_type_5);  slice_6 = convert_element_type_5 = None
        add_4: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(add_3, mul_7);  add_3 = mul_7 = None
        slice_7: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 6, 7)
        sym_min_5: "Sym(Min(6, s57 - 1))" = torch.sym_min(sub_2, 6)
        select_6: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, sym_min_5);  sym_min_5 = None
        convert_element_type_6: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_6, torch.float32);  select_6 = None
        mul_8: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_7, convert_element_type_6);  slice_7 = convert_element_type_6 = None
        add_5: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(add_4, mul_8);  add_4 = mul_8 = None
        slice_8: "f32[16384, 1][Max(1, -s57 + s69 + 8), 1]cuda:0" = torch.ops.aten.slice.Tensor(constant_pad_nd, 1, 7, 8);  constant_pad_nd = None
        sym_min_6: "Sym(Min(7, s57 - 1))" = torch.sym_min(sub_2, 7);  sub_2 = None
        select_7: "bf16[16384, 7168][7168*s57, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, sym_min_6);  arg1_1 = sym_min_6 = None
        convert_element_type_7: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(select_7, torch.float32);  select_7 = None
        mul_9: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_8, convert_element_type_7);  slice_8 = convert_element_type_7 = None
        add_6: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(add_5, mul_9);  add_5 = mul_9 = None
        convert_element_type_8: "bf16[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_6, torch.bfloat16);  add_6 = None
        return (convert_element_type_8,)
