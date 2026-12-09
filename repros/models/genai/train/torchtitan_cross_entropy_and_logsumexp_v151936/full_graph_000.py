class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 151936][151936, 1]cuda:0", primals_2: "i64[16384][1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        amax: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(convert_element_type, [-1], True)
        abs_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.abs.default(amax)
        eq: "b8[16384, 1][1, 1]cuda:0" = torch.ops.aten.eq.Scalar(abs_1, inf);  abs_1 = None
        full_default: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.where.self(eq, full_default, amax);  eq = full_default = amax = None
        squeeze: "f32[16384][1]cuda:0" = torch.ops.aten.squeeze.dims(where, [-1])
        sub: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type, where);  where = None
        exp: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384][1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1]);  exp = None
        log: "f32[16384][1]cuda:0" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        add: "f32[16384][1]cuda:0" = torch.ops.aten.add.Tensor(log, squeeze);  log = squeeze = None
        unsqueeze: "i64[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_2, -1);  primals_2 = None
        gather: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.gather.default(convert_element_type, -1, unsqueeze);  convert_element_type = None
        squeeze_1: "f32[16384][1]cuda:0" = torch.ops.aten.squeeze.dim(gather, -1);  gather = None
        sub_1: "f32[16384][1]cuda:0" = torch.ops.aten.sub.Tensor(add, squeeze_1);  squeeze_1 = None
        sum_2: "f32[][]cuda:0" = torch.ops.aten.sum.default(sub_1);  sub_1 = None
        pow_1: "f32[16384][1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(add, 2)
        sum_3: "f32[][]cuda:0" = torch.ops.aten.sum.default(pow_1);  pow_1 = None
        mul: "f32[][]cuda:0" = torch.ops.aten.mul.Tensor(sum_3, 0.0001);  sum_3 = None
        add_1: "f32[][]cuda:0" = torch.ops.aten.add.Tensor(sum_2, mul);  sum_2 = mul = None
        return (add_1, primals_1, add, unsqueeze)
