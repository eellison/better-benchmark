class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[16384, 1, 256][256, 256, 1]cuda:0", tangents_1: "bf16[16384, 32, 128][4096, 128, 1]cuda:0", tangents_2: "bf16[16384, 4, 128][512, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_6: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_2, torch.float32);  tangents_2 = None
        convert_element_type_7: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        split = torch.ops.aten.split.Tensor(primals_1, 128, -1);  primals_1 = None
        getitem_1: "f32[16384, 1, 128][256, 256, 1]cuda:0" = split[1]
        getitem: "f32[16384, 1, 128][256, 256, 1]cuda:0" = split[0];  split = None
        mul_4: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, getitem_1)
        slice_1: "f32[16384, 4, 64][512, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_4, 2, 0, 64)
        slice_2: "f32[16384, 4, 64][512, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_4, 2, 64, 128);  mul_4 = None
        neg_2: "f32[16384, 4, 64][256, 64, 1]cuda:0" = torch.ops.aten.neg.default(slice_1);  slice_1 = None
        cat_2: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.cat.default([slice_2, neg_2], 2);  slice_2 = neg_2 = None
        convert_element_type_8: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_2, torch.bfloat16);  cat_2 = None
        mul_5: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, getitem);  convert_element_type_6 = None
        convert_element_type_9: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_5, torch.bfloat16);  mul_5 = None
        add_2: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_8, convert_element_type_9);  convert_element_type_8 = convert_element_type_9 = None
        mul_6: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_7, getitem_1);  getitem_1 = None
        slice_3: "f32[16384, 32, 64][4096, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_6, 2, 0, 64)
        slice_4: "f32[16384, 32, 64][4096, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_6, 2, 64, 128);  mul_6 = None
        neg_3: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.neg.default(slice_3);  slice_3 = None
        cat_3: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([slice_4, neg_3], 2);  slice_4 = neg_3 = None
        convert_element_type_10: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_3, torch.bfloat16);  cat_3 = None
        mul_7: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_7, getitem);  convert_element_type_7 = getitem = None
        convert_element_type_11: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_7, torch.bfloat16);  mul_7 = None
        add_3: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_10, convert_element_type_11);  convert_element_type_10 = convert_element_type_11 = None
        return (None, add_3, add_2)
