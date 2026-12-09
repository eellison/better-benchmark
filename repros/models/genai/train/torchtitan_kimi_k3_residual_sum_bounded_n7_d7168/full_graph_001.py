class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "Sym(s57)", primals_2: "bf16[16384, s57, 7168][7168*s57, 7168, 1]cuda:0", primals_3: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0", primals_4: "bf16[16384, 7168][7168, 1]cuda:0", amax: "f32[16384, 1][1, 1]cuda:0", sum_1: "f32[16384, 1][1, 1]cuda:0", tangents_1: "bf16[16384, 7168][7168, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_3: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        sub: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.sub.Tensor(primals_3, amax);  amax = None
        exp: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.exp.default(sub);  sub = None
        div: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        slice_2: "f32[16384, 1][s57 + 1, 1]cuda:0" = torch.ops.aten.slice.Tensor(div, 1, -1, 9223372036854775807)
        mul_4: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, slice_2);  slice_2 = None
        convert_element_type_1: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_4, torch.float32);  primals_4 = None
        mul_5: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, convert_element_type_1);  convert_element_type_1 = None
        sum_3: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_5, [1], True);  mul_5 = None
        convert_element_type_4: "bf16[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        sym_size_int: "Sym(s57 + 1)" = torch.ops.aten.sym_size.int(primals_3, 1);  primals_3 = None
        full: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.full.default([16384, sym_size_int], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  sym_size_int = None
        slice_scatter: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.slice_scatter.default(full, sum_3, 1, -1, 9223372036854775807);  sum_3 = None
        unsqueeze_1: "f32[16384, 1, 7168][7168, 7168, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_3, 1);  convert_element_type_3 = None
        expand: "f32[16384, s57, 7168][7168, 0, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze_1, [16384, primals_1, 7168]);  unsqueeze_1 = primals_1 = None
        slice_1: "f32[16384, s57][s57 + 1, 1]cuda:0" = torch.ops.aten.slice.Tensor(div, 1, 0, -1)
        unsqueeze: "f32[16384, s57, 1][s57 + 1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_1, 2);  slice_1 = None
        mul_6: "f32[16384, s57, 7168][7168*s57, 7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, unsqueeze);  unsqueeze = None
        convert_element_type: "f32[16384, s57, 7168][7168*s57, 7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32);  primals_2 = None
        mul_7: "f32[16384, s57, 7168][7168*s57, 7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, convert_element_type);  expand = convert_element_type = None
        sum_4: "f32[16384, s57, 1][s57, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_7, [2], True);  mul_7 = None
        convert_element_type_5: "bf16[16384, s57, 7168][7168*s57, 7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_6, torch.bfloat16);  mul_6 = None
        squeeze: "f32[16384, s57][s57, 1]cuda:0" = torch.ops.aten.squeeze.dim(sum_4, 2);  sum_4 = None
        slice_scatter_1: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.slice_scatter.default(full, squeeze, 1, 0, -1);  full = squeeze = None
        add_1: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.add.Tensor(slice_scatter, slice_scatter_1);  slice_scatter = slice_scatter_1 = None
        mul_8: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.mul.Tensor(add_1, div);  add_1 = None
        sum_5: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_8, [-1], True)
        neg: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.neg.default(div);  div = None
        fma: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.prims.fma.default(neg, sum_5, mul_8);  neg = sum_5 = mul_8 = None
        return (None, convert_element_type_5, fma, convert_element_type_4)
