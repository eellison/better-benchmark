class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 7168][7168, 1]cuda:0", primals_2: "bf16[7168][1]cuda:0", rsqrt: "f64[16384, 1][1, 1]cuda:0", tangents_1: "bf16[16384, 7168][7168, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_3: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float64);  tangents_1 = None
        convert_element_type: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float64);  primals_1 = None
        mul: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt)
        mul_2: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, mul);  mul = None
        convert_element_type_1: "f64[7168][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float64);  primals_2 = None
        mul_3: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, convert_element_type_1);  convert_element_type_3 = convert_element_type_1 = None
        sum_1: "f64[1, 7168][7168, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_2, [0], True);  mul_2 = None
        view: "f64[7168][1]cuda:0" = torch.ops.aten.reshape.default(sum_1, [7168]);  sum_1 = None
        convert_element_type_4: "bf16[7168][1]cuda:0" = torch.ops.prims.convert_element_type.default(view, torch.bfloat16);  view = None
        mul_4: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_3, convert_element_type)
        mul_5: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_3, rsqrt);  mul_3 = None
        sum_2: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_4, [1], True);  mul_4 = None
        mul_6: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.mul.Scalar(sum_2, -0.5);  sum_2 = None
        pow_2: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(rsqrt, 3);  rsqrt = None
        mul_7: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_6, pow_2);  mul_6 = pow_2 = None
        div: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.div.Scalar(mul_7, 7168);  mul_7 = None
        expand: "f64[16384, 7168][1, 0]cuda:0" = torch.ops.aten.expand.default(div, [16384, 7168]);  div = None
        pow_3: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 1.0);  convert_element_type = None
        mul_8: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Scalar(pow_3, 2.0);  pow_3 = None
        mul_9: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, mul_8);  expand = mul_8 = None
        add_1: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_5, mul_9);  mul_5 = mul_9 = None
        convert_element_type_5: "bf16[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        return (convert_element_type_5, convert_element_type_4)
