class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "f32[3][1]cuda:0", primals_3: "f32[24][1]cuda:0", getitem: "f32[16384, 4][24, 1]cuda:0", getitem_1: "f32[16384, 4][24, 1]cuda:0", view: "f32[16384, 4, 4][24, 4, 1]cuda:0", add_43: "f32[16384, 1, 4][4, 4, 1]cuda:0", tangents_1: "f32[16384, 4][4, 1]cuda:0", tangents_2: "f32[16384, 4][4, 1]cuda:0", tangents_3: "f32[16384, 4, 4][16, 4, 1]cuda:0"):
        # No stacktrace found for following nodes
        neg: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(tangents_3)
        select_2: "f32[][]cuda:0" = torch.ops.aten.select.int(primals_2, 0, 2)
        mul_3: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(view, select_2)
        slice_3: "f32[16][1]cuda:0" = torch.ops.aten.slice.Tensor(primals_3, 0, 8, 9223372036854775807)
        view_1: "f32[4, 4][4, 1]cuda:0" = torch.ops.aten.reshape.default(slice_3, [4, 4]);  slice_3 = None
        add_3: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_3, view_1);  mul_3 = view_1 = None
        amax: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.amax.default(add_3, [-1], True)
        sub: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.sub.Tensor(add_3, amax);  add_3 = amax = None
        exp: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        add_4: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div, 1e-06)
        sum_2: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(add_4, [-2], True)
        add_5: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_2, 1e-06);  sum_2 = None
        div_1: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_4, add_5);  add_4 = None
        sum_3: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_1, [-1], True)
        add_6: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_3, 1e-06);  sum_3 = None
        div_2: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_1, add_6)
        sum_4: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_2, [-2], True)
        add_7: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_4, 1e-06);  sum_4 = None
        div_3: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_2, add_7)
        sum_5: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_3, [-1], True)
        add_8: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_5, 1e-06);  sum_5 = None
        div_4: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_3, add_8)
        sum_6: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_4, [-2], True)
        add_9: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_6, 1e-06);  sum_6 = None
        div_5: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_4, add_9)
        sum_7: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_5, [-1], True)
        add_10: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_7, 1e-06);  sum_7 = None
        div_6: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_5, add_10)
        sum_8: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_6, [-2], True)
        add_11: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_8, 1e-06);  sum_8 = None
        div_7: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_6, add_11)
        sum_9: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_7, [-1], True)
        add_12: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_9, 1e-06);  sum_9 = None
        div_8: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_7, add_12)
        sum_10: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_8, [-2], True)
        add_13: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_10, 1e-06);  sum_10 = None
        div_9: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_8, add_13)
        sum_11: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_9, [-1], True)
        add_14: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_11, 1e-06);  sum_11 = None
        div_10: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_9, add_14)
        sum_12: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_10, [-2], True)
        add_15: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_12, 1e-06);  sum_12 = None
        div_11: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_10, add_15)
        sum_13: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_11, [-1], True)
        add_16: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_13, 1e-06);  sum_13 = None
        div_12: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_11, add_16)
        sum_14: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_12, [-2], True)
        add_17: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_14, 1e-06);  sum_14 = None
        div_13: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_12, add_17)
        sum_15: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_13, [-1], True)
        add_18: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_15, 1e-06);  sum_15 = None
        div_14: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_13, add_18)
        sum_16: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_14, [-2], True)
        add_19: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_16, 1e-06);  sum_16 = None
        div_15: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_14, add_19)
        sum_17: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_15, [-1], True)
        add_20: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_17, 1e-06);  sum_17 = None
        div_16: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_15, add_20)
        sum_18: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_16, [-2], True)
        add_21: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_18, 1e-06);  sum_18 = None
        div_17: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_16, add_21)
        sum_19: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_17, [-1], True)
        add_22: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_19, 1e-06);  sum_19 = None
        div_18: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_17, add_22)
        sum_20: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_18, [-2], True)
        add_23: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_20, 1e-06);  sum_20 = None
        div_19: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_18, add_23)
        sum_21: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_19, [-1], True)
        add_24: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_21, 1e-06);  sum_21 = None
        div_20: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_19, add_24)
        sum_22: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_20, [-2], True)
        add_25: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_22, 1e-06);  sum_22 = None
        div_21: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_20, add_25)
        sum_23: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_21, [-1], True)
        add_26: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_23, 1e-06);  sum_23 = None
        div_22: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_21, add_26)
        sum_24: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_22, [-2], True)
        add_27: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_24, 1e-06);  sum_24 = None
        div_23: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_22, add_27)
        sum_25: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_23, [-1], True)
        add_28: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_25, 1e-06);  sum_25 = None
        div_24: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_23, add_28)
        sum_26: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_24, [-2], True)
        add_29: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_26, 1e-06);  sum_26 = None
        div_25: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_24, add_29)
        sum_27: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_25, [-1], True)
        add_30: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_27, 1e-06);  sum_27 = None
        div_26: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_25, add_30)
        sum_28: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_26, [-2], True)
        add_31: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_28, 1e-06);  sum_28 = None
        div_27: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_26, add_31)
        sum_29: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_27, [-1], True)
        add_32: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_29, 1e-06);  sum_29 = None
        div_28: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_27, add_32)
        sum_30: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_28, [-2], True)
        add_33: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_30, 1e-06);  sum_30 = None
        div_29: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_28, add_33)
        sum_31: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_29, [-1], True)
        add_34: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_31, 1e-06);  sum_31 = None
        div_30: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_29, add_34)
        sum_32: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_30, [-2], True)
        add_35: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_32, 1e-06);  sum_32 = None
        div_31: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_30, add_35)
        sum_33: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_31, [-1], True)
        add_36: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_33, 1e-06);  sum_33 = None
        div_32: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_31, add_36)
        sum_34: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_32, [-2], True)
        add_37: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_34, 1e-06);  sum_34 = None
        div_33: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_32, add_37)
        sum_35: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_33, [-1], True)
        add_38: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_35, 1e-06);  sum_35 = None
        div_34: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_33, add_38)
        sum_36: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_34, [-2], True)
        add_39: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_36, 1e-06);  sum_36 = None
        div_35: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_34, add_39)
        sum_37: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_35, [-1], True)
        add_40: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_37, 1e-06);  sum_37 = None
        div_36: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_35, add_40)
        sum_38: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_36, [-2], True)
        add_41: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_38, 1e-06);  sum_38 = None
        div_37: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_36, add_41)
        sum_39: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(div_37, [-1], True)
        add_42: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_39, 1e-06);  sum_39 = None
        div_38: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_37, add_42)
        div_40: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_38, add_43)
        div_41: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_40, add_43);  div_40 = None
        mul_4: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg, div_41);  neg = div_41 = None
        div_42: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(tangents_3, add_43);  tangents_3 = add_43 = None
        sum_41: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_4, [1], True);  mul_4 = None
        expand: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_41, [16384, 4, 4]);  sum_41 = None
        add_44: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_42, expand);  div_42 = expand = None
        neg_1: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_44)
        div_44: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_38, add_42);  div_38 = None
        mul_5: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_1, div_44);  neg_1 = div_44 = None
        div_45: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_44, add_42);  add_44 = add_42 = None
        sum_42: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        expand_1: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_42, [16384, 4, 4]);  sum_42 = None
        add_45: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_45, expand_1);  div_45 = expand_1 = None
        neg_2: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_45)
        div_47: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_37, add_41);  div_37 = None
        mul_6: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_2, div_47);  neg_2 = div_47 = None
        div_48: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_45, add_41);  add_45 = add_41 = None
        sum_43: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_6, [1], True);  mul_6 = None
        expand_2: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_43, [16384, 4, 4]);  sum_43 = None
        add_46: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_48, expand_2);  div_48 = expand_2 = None
        neg_3: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_46)
        div_50: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_36, add_40);  div_36 = None
        mul_7: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_3, div_50);  neg_3 = div_50 = None
        div_51: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_46, add_40);  add_46 = add_40 = None
        sum_44: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_7, [2], True);  mul_7 = None
        expand_3: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_44, [16384, 4, 4]);  sum_44 = None
        add_47: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_51, expand_3);  div_51 = expand_3 = None
        neg_4: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_47)
        div_53: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_35, add_39);  div_35 = None
        mul_8: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_4, div_53);  neg_4 = div_53 = None
        div_54: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_47, add_39);  add_47 = add_39 = None
        sum_45: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_8, [1], True);  mul_8 = None
        expand_4: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_45, [16384, 4, 4]);  sum_45 = None
        add_48: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_54, expand_4);  div_54 = expand_4 = None
        neg_5: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_48)
        div_56: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_34, add_38);  div_34 = None
        mul_9: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_5, div_56);  neg_5 = div_56 = None
        div_57: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_48, add_38);  add_48 = add_38 = None
        sum_46: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_9, [2], True);  mul_9 = None
        expand_5: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_46, [16384, 4, 4]);  sum_46 = None
        add_49: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_57, expand_5);  div_57 = expand_5 = None
        neg_6: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_49)
        div_59: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_33, add_37);  div_33 = None
        mul_10: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_6, div_59);  neg_6 = div_59 = None
        div_60: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_49, add_37);  add_49 = add_37 = None
        sum_47: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_10, [1], True);  mul_10 = None
        expand_6: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_47, [16384, 4, 4]);  sum_47 = None
        add_50: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_60, expand_6);  div_60 = expand_6 = None
        neg_7: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_50)
        div_62: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_32, add_36);  div_32 = None
        mul_11: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_7, div_62);  neg_7 = div_62 = None
        div_63: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_50, add_36);  add_50 = add_36 = None
        sum_48: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_11, [2], True);  mul_11 = None
        expand_7: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_48, [16384, 4, 4]);  sum_48 = None
        add_51: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_63, expand_7);  div_63 = expand_7 = None
        neg_8: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_51)
        div_65: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_31, add_35);  div_31 = None
        mul_12: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_8, div_65);  neg_8 = div_65 = None
        div_66: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_51, add_35);  add_51 = add_35 = None
        sum_49: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_12, [1], True);  mul_12 = None
        expand_8: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_49, [16384, 4, 4]);  sum_49 = None
        add_52: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_66, expand_8);  div_66 = expand_8 = None
        neg_9: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_52)
        div_68: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_30, add_34);  div_30 = None
        mul_13: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_9, div_68);  neg_9 = div_68 = None
        div_69: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_52, add_34);  add_52 = add_34 = None
        sum_50: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_13, [2], True);  mul_13 = None
        expand_9: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_50, [16384, 4, 4]);  sum_50 = None
        add_53: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_69, expand_9);  div_69 = expand_9 = None
        neg_10: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_53)
        div_71: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_29, add_33);  div_29 = None
        mul_14: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_10, div_71);  neg_10 = div_71 = None
        div_72: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_53, add_33);  add_53 = add_33 = None
        sum_51: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_14, [1], True);  mul_14 = None
        expand_10: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_51, [16384, 4, 4]);  sum_51 = None
        add_54: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_72, expand_10);  div_72 = expand_10 = None
        neg_11: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_54)
        div_74: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_28, add_32);  div_28 = None
        mul_15: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_11, div_74);  neg_11 = div_74 = None
        div_75: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_54, add_32);  add_54 = add_32 = None
        sum_52: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_15, [2], True);  mul_15 = None
        expand_11: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_52, [16384, 4, 4]);  sum_52 = None
        add_55: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_75, expand_11);  div_75 = expand_11 = None
        neg_12: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_55)
        div_77: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_27, add_31);  div_27 = None
        mul_16: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_12, div_77);  neg_12 = div_77 = None
        div_78: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_55, add_31);  add_55 = add_31 = None
        sum_53: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_16, [1], True);  mul_16 = None
        expand_12: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_53, [16384, 4, 4]);  sum_53 = None
        add_56: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_78, expand_12);  div_78 = expand_12 = None
        neg_13: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_56)
        div_80: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_26, add_30);  div_26 = None
        mul_17: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_13, div_80);  neg_13 = div_80 = None
        div_81: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_56, add_30);  add_56 = add_30 = None
        sum_54: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_17, [2], True);  mul_17 = None
        expand_13: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_54, [16384, 4, 4]);  sum_54 = None
        add_57: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_81, expand_13);  div_81 = expand_13 = None
        neg_14: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_57)
        div_83: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_25, add_29);  div_25 = None
        mul_18: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_14, div_83);  neg_14 = div_83 = None
        div_84: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_57, add_29);  add_57 = add_29 = None
        sum_55: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_18, [1], True);  mul_18 = None
        expand_14: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_55, [16384, 4, 4]);  sum_55 = None
        add_58: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_84, expand_14);  div_84 = expand_14 = None
        neg_15: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_58)
        div_86: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_24, add_28);  div_24 = None
        mul_19: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_15, div_86);  neg_15 = div_86 = None
        div_87: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_58, add_28);  add_58 = add_28 = None
        sum_56: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_19, [2], True);  mul_19 = None
        expand_15: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_56, [16384, 4, 4]);  sum_56 = None
        add_59: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_87, expand_15);  div_87 = expand_15 = None
        neg_16: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_59)
        div_89: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_23, add_27);  div_23 = None
        mul_20: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_16, div_89);  neg_16 = div_89 = None
        div_90: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_59, add_27);  add_59 = add_27 = None
        sum_57: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_20, [1], True);  mul_20 = None
        expand_16: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_57, [16384, 4, 4]);  sum_57 = None
        add_60: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_90, expand_16);  div_90 = expand_16 = None
        neg_17: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_60)
        div_92: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_22, add_26);  div_22 = None
        mul_21: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_17, div_92);  neg_17 = div_92 = None
        div_93: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_60, add_26);  add_60 = add_26 = None
        sum_58: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_21, [2], True);  mul_21 = None
        expand_17: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_58, [16384, 4, 4]);  sum_58 = None
        add_61: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_93, expand_17);  div_93 = expand_17 = None
        neg_18: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_61)
        div_95: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_21, add_25);  div_21 = None
        mul_22: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_18, div_95);  neg_18 = div_95 = None
        div_96: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_61, add_25);  add_61 = add_25 = None
        sum_59: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_22, [1], True);  mul_22 = None
        expand_18: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_59, [16384, 4, 4]);  sum_59 = None
        add_62: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_96, expand_18);  div_96 = expand_18 = None
        neg_19: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_62)
        div_98: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_20, add_24);  div_20 = None
        mul_23: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_19, div_98);  neg_19 = div_98 = None
        div_99: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_62, add_24);  add_62 = add_24 = None
        sum_60: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_23, [2], True);  mul_23 = None
        expand_19: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_60, [16384, 4, 4]);  sum_60 = None
        add_63: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_99, expand_19);  div_99 = expand_19 = None
        neg_20: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_63)
        div_101: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_19, add_23);  div_19 = None
        mul_24: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_20, div_101);  neg_20 = div_101 = None
        div_102: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_63, add_23);  add_63 = add_23 = None
        sum_61: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_24, [1], True);  mul_24 = None
        expand_20: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_61, [16384, 4, 4]);  sum_61 = None
        add_64: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_102, expand_20);  div_102 = expand_20 = None
        neg_21: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_64)
        div_104: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_18, add_22);  div_18 = None
        mul_25: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_21, div_104);  neg_21 = div_104 = None
        div_105: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_64, add_22);  add_64 = add_22 = None
        sum_62: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_25, [2], True);  mul_25 = None
        expand_21: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_62, [16384, 4, 4]);  sum_62 = None
        add_65: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_105, expand_21);  div_105 = expand_21 = None
        neg_22: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_65)
        div_107: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_17, add_21);  div_17 = None
        mul_26: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_22, div_107);  neg_22 = div_107 = None
        div_108: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_65, add_21);  add_65 = add_21 = None
        sum_63: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_26, [1], True);  mul_26 = None
        expand_22: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_63, [16384, 4, 4]);  sum_63 = None
        add_66: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_108, expand_22);  div_108 = expand_22 = None
        neg_23: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_66)
        div_110: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_16, add_20);  div_16 = None
        mul_27: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_23, div_110);  neg_23 = div_110 = None
        div_111: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_66, add_20);  add_66 = add_20 = None
        sum_64: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_27, [2], True);  mul_27 = None
        expand_23: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_64, [16384, 4, 4]);  sum_64 = None
        add_67: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_111, expand_23);  div_111 = expand_23 = None
        neg_24: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_67)
        div_113: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_15, add_19);  div_15 = None
        mul_28: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_24, div_113);  neg_24 = div_113 = None
        div_114: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_67, add_19);  add_67 = add_19 = None
        sum_65: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_28, [1], True);  mul_28 = None
        expand_24: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_65, [16384, 4, 4]);  sum_65 = None
        add_68: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_114, expand_24);  div_114 = expand_24 = None
        neg_25: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_68)
        div_116: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_14, add_18);  div_14 = None
        mul_29: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_25, div_116);  neg_25 = div_116 = None
        div_117: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_68, add_18);  add_68 = add_18 = None
        sum_66: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_29, [2], True);  mul_29 = None
        expand_25: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_66, [16384, 4, 4]);  sum_66 = None
        add_69: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_117, expand_25);  div_117 = expand_25 = None
        neg_26: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_69)
        div_119: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_13, add_17);  div_13 = None
        mul_30: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_26, div_119);  neg_26 = div_119 = None
        div_120: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_69, add_17);  add_69 = add_17 = None
        sum_67: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_30, [1], True);  mul_30 = None
        expand_26: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_67, [16384, 4, 4]);  sum_67 = None
        add_70: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_120, expand_26);  div_120 = expand_26 = None
        neg_27: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_70)
        div_122: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_12, add_16);  div_12 = None
        mul_31: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_27, div_122);  neg_27 = div_122 = None
        div_123: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_70, add_16);  add_70 = add_16 = None
        sum_68: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_31, [2], True);  mul_31 = None
        expand_27: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_68, [16384, 4, 4]);  sum_68 = None
        add_71: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_123, expand_27);  div_123 = expand_27 = None
        neg_28: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_71)
        div_125: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_11, add_15);  div_11 = None
        mul_32: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_28, div_125);  neg_28 = div_125 = None
        div_126: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_71, add_15);  add_71 = add_15 = None
        sum_69: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_32, [1], True);  mul_32 = None
        expand_28: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_69, [16384, 4, 4]);  sum_69 = None
        add_72: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_126, expand_28);  div_126 = expand_28 = None
        neg_29: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_72)
        div_128: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_10, add_14);  div_10 = None
        mul_33: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_29, div_128);  neg_29 = div_128 = None
        div_129: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_72, add_14);  add_72 = add_14 = None
        sum_70: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_33, [2], True);  mul_33 = None
        expand_29: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_70, [16384, 4, 4]);  sum_70 = None
        add_73: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_129, expand_29);  div_129 = expand_29 = None
        neg_30: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_73)
        div_131: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_9, add_13);  div_9 = None
        mul_34: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_30, div_131);  neg_30 = div_131 = None
        div_132: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_73, add_13);  add_73 = add_13 = None
        sum_71: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_34, [1], True);  mul_34 = None
        expand_30: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_71, [16384, 4, 4]);  sum_71 = None
        add_74: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_132, expand_30);  div_132 = expand_30 = None
        neg_31: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_74)
        div_134: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_8, add_12);  div_8 = None
        mul_35: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_31, div_134);  neg_31 = div_134 = None
        div_135: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_74, add_12);  add_74 = add_12 = None
        sum_72: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_35, [2], True);  mul_35 = None
        expand_31: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_72, [16384, 4, 4]);  sum_72 = None
        add_75: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_135, expand_31);  div_135 = expand_31 = None
        neg_32: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_75)
        div_137: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_7, add_11);  div_7 = None
        mul_36: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_32, div_137);  neg_32 = div_137 = None
        div_138: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_75, add_11);  add_75 = add_11 = None
        sum_73: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_36, [1], True);  mul_36 = None
        expand_32: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_73, [16384, 4, 4]);  sum_73 = None
        add_76: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_138, expand_32);  div_138 = expand_32 = None
        neg_33: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_76)
        div_140: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_6, add_10);  div_6 = None
        mul_37: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_33, div_140);  neg_33 = div_140 = None
        div_141: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_76, add_10);  add_76 = add_10 = None
        sum_74: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_37, [2], True);  mul_37 = None
        expand_33: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_74, [16384, 4, 4]);  sum_74 = None
        add_77: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_141, expand_33);  div_141 = expand_33 = None
        neg_34: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_77)
        div_143: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_5, add_9);  div_5 = None
        mul_38: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_34, div_143);  neg_34 = div_143 = None
        div_144: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_77, add_9);  add_77 = add_9 = None
        sum_75: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_38, [1], True);  mul_38 = None
        expand_34: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_75, [16384, 4, 4]);  sum_75 = None
        add_78: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_144, expand_34);  div_144 = expand_34 = None
        neg_35: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_78)
        div_146: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_4, add_8);  div_4 = None
        mul_39: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_35, div_146);  neg_35 = div_146 = None
        div_147: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_78, add_8);  add_78 = add_8 = None
        sum_76: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_39, [2], True);  mul_39 = None
        expand_35: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_76, [16384, 4, 4]);  sum_76 = None
        add_79: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_147, expand_35);  div_147 = expand_35 = None
        neg_36: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_79)
        div_149: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_3, add_7);  div_3 = None
        mul_40: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_36, div_149);  neg_36 = div_149 = None
        div_150: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_79, add_7);  add_79 = add_7 = None
        sum_77: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_40, [1], True);  mul_40 = None
        expand_36: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_77, [16384, 4, 4]);  sum_77 = None
        add_80: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_150, expand_36);  div_150 = expand_36 = None
        neg_37: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_80)
        div_152: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_2, add_6);  div_2 = None
        mul_41: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_37, div_152);  neg_37 = div_152 = None
        div_153: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_80, add_6);  add_80 = add_6 = None
        sum_78: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_41, [2], True);  mul_41 = None
        expand_37: "f32[16384, 4, 4][4, 1, 0]cuda:0" = torch.ops.aten.expand.default(sum_78, [16384, 4, 4]);  sum_78 = None
        add_81: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_153, expand_37);  div_153 = expand_37 = None
        neg_38: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(add_81)
        div_155: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(div_1, add_5);  div_1 = None
        mul_42: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg_38, div_155);  neg_38 = div_155 = None
        div_156: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.div.Tensor(add_81, add_5);  add_81 = add_5 = None
        sum_79: "f32[16384, 1, 4][4, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_42, [1], True);  mul_42 = None
        expand_38: "f32[16384, 4, 4][4, 0, 1]cuda:0" = torch.ops.aten.expand.default(sum_79, [16384, 4, 4]);  sum_79 = None
        add_82: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.add.Tensor(div_156, expand_38);  div_156 = expand_38 = None
        mul_43: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(add_82, div);  add_82 = None
        sum_80: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_43, [-1], True)
        neg_39: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.neg.default(div);  div = None
        fma: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.prims.fma.default(neg_39, sum_80, mul_43);  neg_39 = sum_80 = mul_43 = None
        sum_81: "f32[1, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(fma, [0], True)
        view_2: "f32[4, 4][4, 1]cuda:0" = torch.ops.aten.reshape.default(sum_81, [4, 4]);  sum_81 = None
        view_3: "f32[16][1]cuda:0" = torch.ops.aten.reshape.default(view_2, [16]);  view_2 = None
        full_default: "f32[24][1]cuda:0" = torch.ops.aten.full.default([24], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        slice_scatter: "f32[24][1]cuda:0" = torch.ops.aten.slice_scatter.default(full_default, view_3, 0, 8, 9223372036854775807);  view_3 = None
        mul_44: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(fma, view);  view = None
        mul_45: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.mul.Tensor(fma, select_2);  fma = select_2 = None
        sum_82: "f32[][]cuda:0" = torch.ops.aten.sum.default(mul_44);  mul_44 = None
        full_default_1: "f32[3][1]cuda:0" = torch.ops.aten.full.default([3], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        select_scatter: "f32[3][1]cuda:0" = torch.ops.aten.select_scatter.default(full_default_1, sum_82, 0, 2);  sum_82 = None
        mul_46: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(tangents_2, 2);  tangents_2 = None
        select_1: "f32[][]cuda:0" = torch.ops.aten.select.int(primals_2, 0, 1)
        mul_1: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_1, select_1)
        slice_2: "f32[4][1]cuda:0" = torch.ops.aten.slice.Tensor(primals_3, 0, 4, 8)
        add_2: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_1, slice_2);  mul_1 = slice_2 = None
        sigmoid_1: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.sigmoid.default(add_2);  add_2 = None
        sub_1: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid_1)
        mul_47: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(sigmoid_1, sub_1);  sigmoid_1 = sub_1 = None
        mul_48: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_46, mul_47);  mul_46 = mul_47 = None
        sum_83: "f32[1, 4][4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_48, [0], True)
        view_4: "f32[4][1]cuda:0" = torch.ops.aten.reshape.default(sum_83, [4]);  sum_83 = None
        slice_scatter_1: "f32[24][1]cuda:0" = torch.ops.aten.slice_scatter.default(full_default, view_4, 0, 4, 8);  view_4 = None
        add_83: "f32[24][1]cuda:0" = torch.ops.aten.add.Tensor(slice_scatter, slice_scatter_1);  slice_scatter = slice_scatter_1 = None
        mul_49: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_48, getitem_1);  getitem_1 = None
        mul_50: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_48, select_1);  mul_48 = select_1 = None
        sum_84: "f32[][]cuda:0" = torch.ops.aten.sum.default(mul_49);  mul_49 = None
        select_scatter_1: "f32[3][1]cuda:0" = torch.ops.aten.select_scatter.default(full_default_1, sum_84, 0, 1);  sum_84 = None
        add_84: "f32[3][1]cuda:0" = torch.ops.aten.add.Tensor(select_scatter, select_scatter_1);  select_scatter = select_scatter_1 = None
        select: "f32[][]cuda:0" = torch.ops.aten.select.int(primals_2, 0, 0);  primals_2 = None
        mul: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem, select)
        slice_1: "f32[4][1]cuda:0" = torch.ops.aten.slice.Tensor(primals_3, 0, 0, 4);  primals_3 = None
        add: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.add.Tensor(mul, slice_1);  mul = slice_1 = None
        sigmoid: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.sigmoid.default(add);  add = None
        sub_2: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid)
        mul_51: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(sigmoid, sub_2);  sigmoid = sub_2 = None
        mul_52: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(tangents_1, mul_51);  tangents_1 = mul_51 = None
        sum_85: "f32[1, 4][4, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_52, [0], True)
        view_5: "f32[4][1]cuda:0" = torch.ops.aten.reshape.default(sum_85, [4]);  sum_85 = None
        slice_scatter_2: "f32[24][1]cuda:0" = torch.ops.aten.slice_scatter.default(full_default, view_5, 0, 0, 4);  full_default = view_5 = None
        add_85: "f32[24][1]cuda:0" = torch.ops.aten.add.Tensor(add_83, slice_scatter_2);  add_83 = slice_scatter_2 = None
        mul_53: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_52, getitem);  getitem = None
        mul_54: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_52, select);  mul_52 = select = None
        sum_86: "f32[][]cuda:0" = torch.ops.aten.sum.default(mul_53);  mul_53 = None
        select_scatter_2: "f32[3][1]cuda:0" = torch.ops.aten.select_scatter.default(full_default_1, sum_86, 0, 0);  full_default_1 = sum_86 = None
        add_86: "f32[3][1]cuda:0" = torch.ops.aten.add.Tensor(add_84, select_scatter_2);  add_84 = select_scatter_2 = None
        view_6: "f32[16384, 16][16, 1]cuda:0" = torch.ops.aten.reshape.default(mul_45, [16384, 16]);  mul_45 = None
        cat: "f32[16384, 24][24, 1]cuda:0" = torch.ops.aten.cat.default([mul_54, mul_50, view_6], 1);  mul_54 = mul_50 = view_6 = None
        return (cat, add_86, add_85)
