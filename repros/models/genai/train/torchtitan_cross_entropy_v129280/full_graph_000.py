class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 129280][129280, 1]cuda:0", primals_2: "i64[16384][1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 129280][129280, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        amax: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(convert_element_type, [1], True)
        sub: "f32[16384, 129280][129280, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type, amax);  convert_element_type = None
        exp: "f32[16384, 129280][129280, 1]cuda:0" = torch.ops.aten.exp.default(sub)
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [1], True);  exp = None
        log: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        sub_1: "f32[16384, 129280][129280, 1]cuda:0" = torch.ops.aten.sub.Tensor(sub, log);  sub = None
        ne: "b8[16384][1]cuda:0" = torch.ops.aten.ne.Scalar(primals_2, -100)
        full_default: "i64[][]cuda:0" = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "i64[16384][1]cuda:0" = torch.ops.aten.where.self(ne, primals_2, full_default);  full_default = None
        unsqueeze: "i64[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(where, 1);  where = None
        gather: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.gather.default(sub_1, 1, unsqueeze);  sub_1 = unsqueeze = None
        squeeze: "f32[16384][1]cuda:0" = torch.ops.aten.squeeze.dim(gather, 1);  gather = None
        neg: "f32[16384][1]cuda:0" = torch.ops.aten.neg.default(squeeze);  squeeze = None
        full_default_1: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "f32[16384][1]cuda:0" = torch.ops.aten.where.self(ne, neg, full_default_1);  ne = neg = full_default_1 = None
        ne_2: "b8[16384][1]cuda:0" = torch.ops.aten.ne.Scalar(primals_2, -100)
        sum_2: "i64[][]cuda:0" = torch.ops.aten.sum.default(ne_2);  ne_2 = None
        convert_element_type_1: "f32[][]cuda:0" = torch.ops.prims.convert_element_type.default(sum_2, torch.float32);  sum_2 = None
        sum_3: "f32[][]cuda:0" = torch.ops.aten.sum.default(where_1);  where_1 = None
        div: "f32[][]cuda:0" = torch.ops.aten.div.Tensor(sum_3, convert_element_type_1);  sum_3 = None
        return (div, primals_1, primals_2, amax, log, convert_element_type_1)
