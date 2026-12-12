class GraphModule(torch.nn.Module):
    def forward(self, primals_3: "f32[16384, 1, 32][32, 32, 1]cuda:0", primals_4: "f32[16384, 1, 32][32, 32, 1]cuda:0", tangents_1: "bf16[16384, 128, 192][24576, 192, 1]cuda:0", tangents_2: "bf16[16384, 1, 64][64, 64, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_4: "f32[16384, 1, 64][64, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_2, torch.float32);  tangents_2 = None
        view_4: "f32[16384, 1, 32, 2][64, 64, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_4, [16384, 1, 32, 2]);  convert_element_type_4 = None
        select: "f32[16384, 1, 32][64, 64, 2]cuda:0" = torch.ops.aten.select.int(view_4, -1, 0)
        select_1: "f32[16384, 1, 32][64, 64, 2]cuda:0" = torch.ops.aten.select.int(view_4, -1, 1);  view_4 = None
        mul_8: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_1, primals_3)
        mul_9: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_1, primals_4);  select_1 = None
        neg: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.neg.default(select)
        mul_10: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg, primals_4);  neg = None
        add_2: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_8, mul_10);  mul_8 = mul_10 = None
        mul_11: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select, primals_3);  select = None
        add_3: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_9, mul_11);  mul_9 = mul_11 = None
        unsqueeze_5: "f32[16384, 1, 32, 1][32, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_3, 3);  add_3 = None
        unsqueeze_6: "f32[16384, 1, 32, 1][32, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_2, 3);  add_2 = None
        cat_3: "f32[16384, 1, 32, 2][64, 64, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_5, unsqueeze_6], -1);  unsqueeze_5 = unsqueeze_6 = None
        view_5: "f32[16384, 1, 64][64, 64, 1]cuda:0" = torch.ops.aten.reshape.default(cat_3, [16384, 1, 64]);  cat_3 = None
        convert_element_type_5: "bf16[16384, 1, 64][64, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_5, torch.bfloat16);  view_5 = None
        squeeze: "bf16[16384, 64][64, 1]cuda:0" = torch.ops.aten.squeeze.dim(convert_element_type_5, 1);  convert_element_type_5 = None
        slice_1: "bf16[16384, 128, 128][24576, 192, 1]cuda:0" = torch.ops.aten.slice.Tensor(tangents_1, 2, 0, 128)
        slice_2: "bf16[16384, 128, 64][24576, 192, 1]cuda:0" = torch.ops.aten.slice.Tensor(tangents_1, 2, 128, 192);  tangents_1 = None
        convert_element_type_6: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(slice_2, torch.float32);  slice_2 = None
        view_6: "f32[16384, 128, 32, 2][8192, 64, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_6, [16384, 128, 32, 2]);  convert_element_type_6 = None
        select_2: "f32[16384, 128, 32][8192, 64, 2]cuda:0" = torch.ops.aten.select.int(view_6, -1, 0)
        select_3: "f32[16384, 128, 32][8192, 64, 2]cuda:0" = torch.ops.aten.select.int(view_6, -1, 1);  view_6 = None
        mul_12: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_3, primals_3)
        mul_13: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_3, primals_4);  select_3 = None
        neg_1: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.neg.default(select_2)
        mul_14: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_1, primals_4);  neg_1 = primals_4 = None
        add_4: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_12, mul_14);  mul_12 = mul_14 = None
        mul_15: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_2, primals_3);  select_2 = primals_3 = None
        add_5: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_13, mul_15);  mul_13 = mul_15 = None
        unsqueeze_7: "f32[16384, 128, 32, 1][4096, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_5, 3);  add_5 = None
        unsqueeze_8: "f32[16384, 128, 32, 1][4096, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_4, 3);  add_4 = None
        cat_4: "f32[16384, 128, 32, 2][8192, 64, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_7, unsqueeze_8], -1);  unsqueeze_7 = unsqueeze_8 = None
        view_7: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.reshape.default(cat_4, [16384, 128, 64]);  cat_4 = None
        convert_element_type_7: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_7, torch.bfloat16);  view_7 = None
        cat_5: "bf16[16384, 128, 192][24576, 192, 1]cuda:0" = torch.ops.aten.cat.default([slice_1, convert_element_type_7], 2);  slice_1 = convert_element_type_7 = None
        return (cat_5, squeeze, None, None)
