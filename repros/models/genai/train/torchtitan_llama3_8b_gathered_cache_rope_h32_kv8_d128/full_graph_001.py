class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8192, 128][128, 1]cuda:0", primals_2: "i64[16384][1]cuda:0", tangents_1: "bf16[16384, 32, 128][4096, 128, 1]cuda:0", tangents_2: "bf16[16384, 8, 128][1024, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_4: "f32[16384, 8, 128][1024, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_2, torch.float32);  tangents_2 = None
        view_6: "f32[16384, 8, 64, 2][1024, 128, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_4, [16384, 8, 64, 2]);  convert_element_type_4 = None
        select_2: "f32[16384, 8, 64][1024, 128, 2]cuda:0" = torch.ops.aten.select.int(view_6, -1, 0)
        select_3: "f32[16384, 8, 64][1024, 128, 2]cuda:0" = torch.ops.aten.select.int(view_6, -1, 1);  view_6 = None
        index: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.index.Tensor(primals_1, [primals_2]);  primals_1 = primals_2 = None
        view: "f32[16384, 1, 128][128, 128, 1]cuda:0" = torch.ops.aten.reshape.default(index, [16384, 1, -1]);  index = None
        view_1: "f32[16384, 1, 64, 2][128, 128, 2, 1]cuda:0" = torch.ops.aten.reshape.default(view, [16384, 1, 64, 2]);  view = None
        select: "f32[16384, 1, 64][128, 128, 2]cuda:0" = torch.ops.aten.select.int(view_1, 3, 0)
        mul_8: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_3, select)
        select_1: "f32[16384, 1, 64][128, 128, 2]cuda:0" = torch.ops.aten.select.int(view_1, 3, 1);  view_1 = None
        mul_9: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_3, select_1);  select_3 = None
        neg: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.neg.default(select_2)
        mul_10: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg, select_1);  neg = None
        add_2: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_8, mul_10);  mul_8 = mul_10 = None
        mul_11: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_2, select);  select_2 = None
        add_3: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_9, mul_11);  mul_9 = mul_11 = None
        unsqueeze_4: "f32[16384, 8, 64, 1][512, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_3, 3);  add_3 = None
        unsqueeze_5: "f32[16384, 8, 64, 1][512, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_2, 3);  add_2 = None
        cat_2: "f32[16384, 8, 64, 2][1024, 128, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_4, unsqueeze_5], -1);  unsqueeze_4 = unsqueeze_5 = None
        view_7: "f32[16384, 8, 128][1024, 128, 1]cuda:0" = torch.ops.aten.reshape.default(cat_2, [16384, 8, 128]);  cat_2 = None
        convert_element_type_5: "bf16[16384, 8, 128][1024, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_7, torch.bfloat16);  view_7 = None
        convert_element_type_6: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        view_8: "f32[16384, 32, 64, 2][4096, 128, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_6, [16384, 32, 64, 2]);  convert_element_type_6 = None
        select_4: "f32[16384, 32, 64][4096, 128, 2]cuda:0" = torch.ops.aten.select.int(view_8, -1, 0)
        select_5: "f32[16384, 32, 64][4096, 128, 2]cuda:0" = torch.ops.aten.select.int(view_8, -1, 1);  view_8 = None
        mul_12: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_5, select)
        mul_13: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_5, select_1);  select_5 = None
        neg_1: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.neg.default(select_4)
        mul_14: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_1, select_1);  neg_1 = select_1 = None
        add_4: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_12, mul_14);  mul_12 = mul_14 = None
        mul_15: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_4, select);  select_4 = select = None
        add_5: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_13, mul_15);  mul_13 = mul_15 = None
        unsqueeze_6: "f32[16384, 32, 64, 1][2048, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_5, 3);  add_5 = None
        unsqueeze_7: "f32[16384, 32, 64, 1][2048, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_4, 3);  add_4 = None
        cat_3: "f32[16384, 32, 64, 2][4096, 128, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_6, unsqueeze_7], -1);  unsqueeze_6 = unsqueeze_7 = None
        view_9: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(cat_3, [16384, 32, 128]);  cat_3 = None
        convert_element_type_7: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_9, torch.bfloat16);  view_9 = None
        return (None, None, convert_element_type_7, convert_element_type_5)
