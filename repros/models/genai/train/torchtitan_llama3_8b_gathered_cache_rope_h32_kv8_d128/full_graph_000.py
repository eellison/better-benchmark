class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8192, 128][128, 1]cuda:0", primals_2: "i64[16384][1]cuda:0", primals_3: "bf16[16384, 32, 128][4096, 128, 1]cuda:0", primals_4: "bf16[16384, 8, 128][1024, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        index: "f32[16384, 128][128, 1]cuda:0" = torch.ops.aten.index.Tensor(primals_1, [primals_2])
        view: "f32[16384, 1, 128][128, 128, 1]cuda:0" = torch.ops.aten.reshape.default(index, [16384, 1, -1]);  index = None
        view_1: "f32[16384, 1, 64, 2][128, 128, 2, 1]cuda:0" = torch.ops.aten.reshape.default(view, [16384, 1, 64, 2]);  view = None
        select: "f32[16384, 1, 64][128, 128, 2]cuda:0" = torch.ops.aten.select.int(view_1, 3, 0)
        select_1: "f32[16384, 1, 64][128, 128, 2]cuda:0" = torch.ops.aten.select.int(view_1, 3, 1);  view_1 = None
        convert_element_type: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        view_2: "f32[16384, 32, 64, 2][4096, 128, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type, [16384, 32, 64, 2]);  convert_element_type = None
        unbind = torch.ops.aten.unbind.int(view_2, -1);  view_2 = None
        getitem: "f32[16384, 32, 64][4096, 128, 2]cuda:0" = unbind[0]
        getitem_1: "f32[16384, 32, 64][4096, 128, 2]cuda:0" = unbind[1];  unbind = None
        mul: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem, select)
        mul_1: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_1, select_1)
        sub: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul, mul_1);  mul = mul_1 = None
        mul_2: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem, select_1);  getitem = None
        mul_3: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_1, select);  getitem_1 = None
        add: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        unsqueeze: "f32[16384, 32, 64, 1][2048, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sub, 3);  sub = None
        unsqueeze_1: "f32[16384, 32, 64, 1][2048, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add, 3);  add = None
        cat: "f32[16384, 32, 64, 2][4096, 128, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None
        view_3: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(cat, [16384, 32, 128]);  cat = None
        convert_element_type_1: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_3, torch.bfloat16);  view_3 = None
        convert_element_type_2: "f32[16384, 8, 128][1024, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_4, torch.float32);  primals_4 = None
        view_4: "f32[16384, 8, 64, 2][1024, 128, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_2, [16384, 8, 64, 2]);  convert_element_type_2 = None
        unbind_1 = torch.ops.aten.unbind.int(view_4, -1);  view_4 = None
        getitem_2: "f32[16384, 8, 64][1024, 128, 2]cuda:0" = unbind_1[0]
        getitem_3: "f32[16384, 8, 64][1024, 128, 2]cuda:0" = unbind_1[1];  unbind_1 = None
        mul_4: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_2, select)
        mul_5: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_3, select_1)
        sub_1: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        mul_6: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_2, select_1);  getitem_2 = select_1 = None
        mul_7: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_3, select);  getitem_3 = select = None
        add_1: "f32[16384, 8, 64][512, 64, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
        unsqueeze_2: "f32[16384, 8, 64, 1][512, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sub_1, 3);  sub_1 = None
        unsqueeze_3: "f32[16384, 8, 64, 1][512, 64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_1, 3);  add_1 = None
        cat_1: "f32[16384, 8, 64, 2][1024, 128, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], -1);  unsqueeze_2 = unsqueeze_3 = None
        view_5: "f32[16384, 8, 128][1024, 128, 1]cuda:0" = torch.ops.aten.reshape.default(cat_1, [16384, 8, 128]);  cat_1 = None
        convert_element_type_3: "bf16[16384, 8, 128][1024, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_5, torch.bfloat16);  view_5 = None
        return (convert_element_type_1, convert_element_type_3, primals_1, primals_2)
