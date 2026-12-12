class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 151936][151936, 1]cuda:0", primals_2: "i64[16384][1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        amax: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(convert_element_type, [-1], True)
        sub: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type, amax);  convert_element_type = None
        exp: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub)
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1], True);  exp = None
        log: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        sub_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(sub, log);  sub = None
        unsqueeze: "i64[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_2, -1);  primals_2 = None
        gather: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.gather.default(sub_1, -1, unsqueeze)
        squeeze: "f32[16384][1]cuda:0" = torch.ops.aten.squeeze.dim(gather, -1);  gather = None
        exp_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub_1)
        mul: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.mul.Tensor(exp_1, sub_1);  exp_1 = sub_1 = None
        sum_2: "f32[16384][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul, [-1]);  mul = None
        neg: "f32[16384][1]cuda:0" = torch.ops.aten.neg.default(sum_2);  sum_2 = None
        sum_3: "f32[][]cuda:0" = torch.ops.aten.sum.default(squeeze);  squeeze = None
        sum_4: "f32[][]cuda:0" = torch.ops.aten.sum.default(neg);  neg = None
        mul_1: "f32[][]cuda:0" = torch.ops.aten.mul.Tensor(sum_4, 0.01);  sum_4 = None
        add: "f32[][]cuda:0" = torch.ops.aten.add.Tensor(sum_3, mul_1);  sum_3 = mul_1 = None
        return (add, primals_1, amax, log, unsqueeze)
