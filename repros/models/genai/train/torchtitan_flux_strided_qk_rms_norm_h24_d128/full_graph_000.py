class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[2, 1536, 9216][14155776, 9216, 1]cuda:0", primals_2: "bf16[128][1]cuda:0", primals_3: "bf16[128][1]cuda:0"):
        # No stacktrace found for following nodes
        view: "bf16[2, 1536, 3, 24, 128][14155776, 9216, 3072, 128, 1]cuda:0" = torch.ops.aten.reshape.default(primals_1, [2, 1536, 3, 24, 128]);  primals_1 = None
        unbind = torch.ops.aten.unbind.int(view, 2);  view = None
        getitem: "bf16[2, 1536, 24, 128][14155776, 9216, 128, 1]cuda:0" = unbind[0]
        getitem_1: "bf16[2, 1536, 24, 128][14155776, 9216, 128, 1]cuda:0" = unbind[1]
        getitem_2: "bf16[2, 1536, 24, 128][14155776, 9216, 128, 1]cuda:0" = unbind[2];  unbind = None
        convert_element_type: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem, torch.float32)
        pow_1: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [3], True);  pow_1 = None
        add: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-05);  mean = None
        rsqrt: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_1: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = None
        convert_element_type_1: "bf16[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        convert_element_type_2: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_1, torch.float32)
        pow_2: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_2, 2)
        mean_1: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_2, [3], True);  pow_2 = None
        add_1: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean_1, 1e-05);  mean_1 = None
        rsqrt_1: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        mul_2: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, rsqrt_1);  convert_element_type_2 = None
        mul_3: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, primals_3);  mul_2 = None
        convert_element_type_3: "bf16[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        return (convert_element_type_1, convert_element_type_3, getitem_2, primals_2, primals_3, getitem, getitem_1, rsqrt, rsqrt_1)
