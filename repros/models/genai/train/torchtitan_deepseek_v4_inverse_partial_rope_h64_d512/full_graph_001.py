class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "f32[16384, 1, 32][32, 32, 1]cuda:0", primals_3: "f32[16384, 1, 32][32, 32, 1]cuda:0", tangents_1: "bf16[16384, 64, 512][32768, 512, 1]cuda:0"):
        # No stacktrace found for following nodes
        slice_1: "bf16[16384, 64, 448][32768, 512, 1]cuda:0" = torch.ops.aten.slice.Tensor(tangents_1, 2, 0, 448)
        slice_2: "bf16[16384, 64, 64][32768, 512, 1]cuda:0" = torch.ops.aten.slice.Tensor(tangents_1, 2, 448, 512);  tangents_1 = None
        convert_element_type_2: "f32[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(slice_2, torch.float32);  slice_2 = None
        view_2: "f32[16384, 64, 32, 2][4096, 64, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_2, [16384, 64, 32, 2]);  convert_element_type_2 = None
        select: "f32[16384, 64, 32][4096, 64, 2]cuda:0" = torch.ops.aten.select.int(view_2, -1, 0)
        select_1: "f32[16384, 64, 32][4096, 64, 2]cuda:0" = torch.ops.aten.select.int(view_2, -1, 1);  view_2 = None
        mul_4: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_1, primals_2)
        neg: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.neg.default(primals_3);  primals_3 = None
        mul_5: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_1, neg);  select_1 = None
        neg_1: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.neg.default(select)
        mul_6: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_1, neg);  neg_1 = neg = None
        add_1: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_4, mul_6);  mul_4 = mul_6 = None
        mul_7: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select, primals_2);  select = primals_2 = None
        add_2: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_5, mul_7);  mul_5 = mul_7 = None
        unsqueeze_2: "f32[16384, 64, 32, 1][2048, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_2, 3);  add_2 = None
        unsqueeze_3: "f32[16384, 64, 32, 1][2048, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_1, 3);  add_1 = None
        cat_2: "f32[16384, 64, 32, 2][4096, 64, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], -1);  unsqueeze_2 = unsqueeze_3 = None
        view_3: "f32[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.aten.reshape.default(cat_2, [16384, 64, 64]);  cat_2 = None
        convert_element_type_3: "bf16[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_3, torch.bfloat16);  view_3 = None
        cat_3: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.cat.default([slice_1, convert_element_type_3], 2);  slice_1 = convert_element_type_3 = None
        return (cat_3, None, None)
