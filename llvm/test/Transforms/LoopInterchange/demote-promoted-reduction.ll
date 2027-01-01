; A sum that the innermost loop keeps in a register, loaded in front of the loop
; and stored to the same place behind it, is what "C[i][j] += A[i][k] * B[k][j]"
; is after loop-invariant code motion. It keeps the loops from being
; interchanged. The pass puts the load and the store back into the loop before
; it looks at the nest, and takes them out again if nothing is interchanged.
;
;   gemm:   the innermost two loops change places; the sum of each element is
;           still taken in the same order, so this needs no reassociation.
;   rowsum: "z[i] += A[i][j]" walks A in the order of memory already. Left as
;           it was, exactly.
;   total:  "z[0] += A[i][j]", column by column. Interchanging would add the
;           elements in another order: the place of the sum does not move in
;           either loop. Left as it was.
;
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -pass-remarks=loop-interchange 2>&1 | FileCheck %s --check-prefixes=CHECK,ON
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -loop-interchange-demote-promoted-reductions=false \
; RUN:   -pass-remarks=loop-interchange 2>&1 | FileCheck %s --check-prefixes=CHECK,OFF

; ON: remark: {{.*}} Loop interchanged with enclosing loop.
; ON-NOT: remark:
; OFF-NOT: remark:

; CHECK-LABEL: define void @gemm(
; ON-NOT: phi double
; ON: [[SUM:%.*]] = load double, ptr %arrayidx18
; ON: %add = fadd double [[SUM]], %mul
; ON-NEXT: store double %add, ptr %arrayidx18
; OFF: %arrayidx18.promoted = load double, ptr %arrayidx18
; OFF: phi double [ %arrayidx18.promoted, %for.cond5.preheader ], [ %add, %for.body8 ]

; CHECK-LABEL: define void @rowsum(
; CHECK: %arrayidx8.promoted = load double, ptr %arrayidx8
; CHECK: phi double [ %arrayidx8.promoted, %for.cond1.preheader ], [ %add, %for.body4 ]
; CHECK: %add = fadd double
; CHECK-NOT: store double
; CHECK: for.inc9:
; CHECK: store double %add{{.*}}, ptr %arrayidx8

; CHECK-LABEL: define void @total(
; CHECK: %z.promoted8 = load double, ptr @z
; CHECK: for.body4:
; CHECK-NOT: store double
; CHECK: for.end9:

@A = global [100 x [100 x double]] zeroinitializer, align 16
@B = global [100 x [100 x double]] zeroinitializer, align 16
@C = global [100 x [100 x double]] zeroinitializer, align 16
@z = global [100 x double] zeroinitializer, align 16

define void @gemm() {
entry:
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %entry, %for.inc22
  %i.012 = phi i32 [ 0, %entry ], [ %inc23, %for.inc22 ]
  %idxprom = zext nneg i32 %i.012 to i64
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @A, i64 %idxprom
  %arrayidx16 = getelementptr inbounds nuw [800 x i8], ptr @C, i64 %idxprom
  br label %for.cond5.preheader

for.cond5.preheader:                              ; preds = %for.cond1.preheader, %for.inc19
  %j.011 = phi i32 [ 0, %for.cond1.preheader ], [ %inc20, %for.inc19 ]
  %idxprom13 = zext nneg i32 %j.011 to i64
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @B, i64 %idxprom13
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx16, i64 %idxprom13
  %arrayidx18.promoted = load double, ptr %arrayidx18, align 8
  br label %for.body8

for.body8:                                        ; preds = %for.cond5.preheader, %for.body8
  %0 = phi double [ %arrayidx18.promoted, %for.cond5.preheader ], [ %add, %for.body8 ]
  %k.010 = phi i32 [ 0, %for.cond5.preheader ], [ %inc, %for.body8 ]
  %idxprom9 = zext nneg i32 %k.010 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %idxprom9
  %1 = load double, ptr %arrayidx10, align 8
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %idxprom9
  %2 = load double, ptr %gep, align 8
  %mul = fmul double %1, %2
  %add = fadd double %0, %mul
  %inc = add nuw nsw i32 %k.010, 1
  %cmp6 = icmp samesign ult i32 %k.010, 99
  br i1 %cmp6, label %for.body8, label %for.inc19, !llvm.loop !11

for.inc19:                                        ; preds = %for.body8
  store double %add, ptr %arrayidx18, align 8
  %inc20 = add nuw nsw i32 %j.011, 1
  %cmp2 = icmp samesign ult i32 %j.011, 99
  br i1 %cmp2, label %for.cond5.preheader, label %for.inc22, !llvm.loop !13

for.inc22:                                        ; preds = %for.inc19
  %inc23 = add nuw nsw i32 %i.012, 1
  %cmp = icmp samesign ult i32 %i.012, 99
  br i1 %cmp, label %for.cond1.preheader, label %for.end24, !llvm.loop !14

for.end24:                                        ; preds = %for.inc22
  ret void
}

declare void @llvm.lifetime.start.p0(ptr captures(none))

declare void @llvm.lifetime.end.p0(ptr captures(none))

define void @rowsum() {
entry:
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %entry, %for.inc9
  %i.07 = phi i32 [ 0, %entry ], [ %inc10, %for.inc9 ]
  %idxprom = zext nneg i32 %i.07 to i64
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @A, i64 %idxprom
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr @z, i64 %idxprom
  %arrayidx8.promoted = load double, ptr %arrayidx8, align 8
  br label %for.body4

for.body4:                                        ; preds = %for.cond1.preheader, %for.body4
  %0 = phi double [ %arrayidx8.promoted, %for.cond1.preheader ], [ %add, %for.body4 ]
  %j.06 = phi i32 [ 0, %for.cond1.preheader ], [ %inc, %for.body4 ]
  %idxprom5 = zext nneg i32 %j.06 to i64
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %idxprom5
  %1 = load double, ptr %arrayidx6, align 8
  %add = fadd double %0, %1
  %inc = add nuw nsw i32 %j.06, 1
  %cmp2 = icmp samesign ult i32 %j.06, 99
  br i1 %cmp2, label %for.body4, label %for.inc9, !llvm.loop !15

for.inc9:                                         ; preds = %for.body4
  store double %add, ptr %arrayidx8, align 8
  %inc10 = add nuw nsw i32 %i.07, 1
  %cmp = icmp samesign ult i32 %i.07, 99
  br i1 %cmp, label %for.cond1.preheader, label %for.end11, !llvm.loop !16

for.end11:                                        ; preds = %for.inc9
  ret void
}

define void @total() {
entry:
  %z.promoted8 = load double, ptr @z, align 16
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %entry, %for.inc7
  %add.lcssa9 = phi double [ %z.promoted8, %entry ], [ %add, %for.inc7 ]
  %j.07 = phi i32 [ 0, %entry ], [ %inc8, %for.inc7 ]
  %idxprom5 = zext nneg i32 %j.07 to i64
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @A, i64 %idxprom5
  br label %for.body4

for.body4:                                        ; preds = %for.cond1.preheader, %for.body4
  %add6 = phi double [ %add.lcssa9, %for.cond1.preheader ], [ %add, %for.body4 ]
  %i.05 = phi i32 [ 0, %for.cond1.preheader ], [ %inc, %for.body4 ]
  %idxprom = zext nneg i32 %i.05 to i64
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %idxprom
  %0 = load double, ptr %gep, align 8
  %add = fadd double %add6, %0
  %inc = add nuw nsw i32 %i.05, 1
  %cmp2 = icmp samesign ult i32 %i.05, 99
  br i1 %cmp2, label %for.body4, label %for.inc7, !llvm.loop !17

for.inc7:                                         ; preds = %for.body4
  %inc8 = add nuw nsw i32 %j.07, 1
  %cmp = icmp samesign ult i32 %j.07, 99
  br i1 %cmp, label %for.cond1.preheader, label %for.end9, !llvm.loop !18

for.end9:                                         ; preds = %for.inc7
  store double %add, ptr @z, align 16
  ret void
}

!4 = !{!5, !6, i64 0}
!5 = !{!"__libc_errno", !6, i64 0}
!6 = !{!"int", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"double", !7, i64 0}
!11 = distinct !{!11, !12}
!12 = !{!"llvm.loop.mustprogress"}
!13 = distinct !{!13, !12}
!14 = distinct !{!14, !12}
!15 = distinct !{!15, !12}
!16 = distinct !{!16, !12}
!17 = distinct !{!17, !12}
!18 = distinct !{!18, !12}
