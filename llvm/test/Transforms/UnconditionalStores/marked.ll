; With "only-marked", as the pass is in the default pipeline, a store under a
; condition is made unconditional only in a loop that asks for it and in a
; function that does: "#pragma loopopt unconditional_stores" in Clang, in
; front of a loop or of a function.
;
; RUN: opt -passes='unconditional-stores<only-marked>,verify' -S %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MARKED
; RUN: opt -passes='unconditional-stores,verify' -S %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,ALL

; CHECK-LABEL: define void @st(
; CHECK: select i1

; CHECK-LABEL: define void @st0(
; MARKED-NOT: select i1
; ALL: select i1

; CHECK-LABEL: define void @by_function(
; CHECK: select i1

; CHECK-LABEL: define void @st1(
; CHECK: select i1

define void @st(ptr %a, i32 %n) {
entry:
  %cmp6 = icmp sgt i32 %n, 0
  br i1 %cmp6, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.inc
  %i.07 = phi i32 [ %inc, %for.inc ], [ 0, %entry ]
  %mul = shl nuw nsw i32 %i.07, 1
  %idxprom = zext nneg i32 %mul to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %cmp1 = fcmp ogt double %0, 1.000000e+00
  br i1 %cmp1, label %if.then, label %for.inc

if.then:                                          ; preds = %for.body
  %mul2 = fmul nnan double %0, 2.000000e+00
  store double %mul2, ptr %arrayidx, align 8
  br label %for.inc

for.inc:                                          ; preds = %for.body, %if.then
  %inc = add nuw nsw i32 %i.07, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !11

for.end:                                          ; preds = %for.inc, %entry
  ret void
}

declare void @llvm.lifetime.start.p0(ptr captures(none))

declare void @llvm.lifetime.end.p0(ptr captures(none))

define void @st0(ptr %a, i32 %n) {
entry:
  %cmp6 = icmp sgt i32 %n, 0
  br i1 %cmp6, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.inc
  %i.07 = phi i32 [ %inc, %for.inc ], [ 0, %entry ]
  %mul = shl nuw nsw i32 %i.07, 1
  %idxprom = zext nneg i32 %mul to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %cmp1 = fcmp ogt double %0, 1.000000e+00
  br i1 %cmp1, label %if.then, label %for.inc

if.then:                                          ; preds = %for.body
  %mul2 = fmul nnan double %0, 2.000000e+00
  store double %mul2, ptr %arrayidx, align 8
  br label %for.inc

for.inc:                                          ; preds = %for.body, %if.then
  %inc = add nuw nsw i32 %i.07, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !14

for.end:                                          ; preds = %for.inc, %entry
  ret void
}

define void @by_function(ptr %a, i32 %n) "unconditional-stores" {
entry:
  %cmp6 = icmp sgt i32 %n, 0
  br i1 %cmp6, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.inc
  %i.07 = phi i32 [ %inc, %for.inc ], [ 0, %entry ]
  %mul = shl nuw nsw i32 %i.07, 1
  %idxprom = zext nneg i32 %mul to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %cmp1 = fcmp ogt double %0, 1.000000e+00
  br i1 %cmp1, label %if.then, label %for.inc

if.then:                                          ; preds = %for.body
  %mul2 = fmul nnan double %0, 2.000000e+00
  store double %mul2, ptr %arrayidx, align 8
  br label %for.inc

for.inc:                                          ; preds = %for.body, %if.then
  %inc = add nuw nsw i32 %i.07, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end

for.end:                                          ; preds = %for.inc, %entry
  ret void
}

define void @st1(ptr %a, i32 %n) {
entry:
  %cmp6 = icmp sgt i32 %n, 0
  br i1 %cmp6, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.inc
  %i.07 = phi i32 [ %inc, %for.inc ], [ 0, %entry ]
  %mul = shl nuw nsw i32 %i.07, 1
  %idxprom = zext nneg i32 %mul to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %cmp1 = fcmp ogt double %0, 1.000000e+00
  br i1 %cmp1, label %if.then, label %for.inc

if.then:                                          ; preds = %for.body
  %mul2 = fmul nnan double %0, 2.000000e+00
  store double %mul2, ptr %arrayidx, align 8
  br label %for.inc

for.inc:                                          ; preds = %for.body, %if.then
  %inc = add nuw nsw i32 %i.07, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !15

for.end:                                          ; preds = %for.inc, %entry
  ret void
}

!4 = !{!5, !6, i64 0}
!5 = !{!"__libc_errno", !6, i64 0}
!6 = !{!"int", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"double", !7, i64 0}
!11 = distinct !{!11, !12, !13}
!12 = !{!"llvm.loop.mustprogress"}
!13 = !{!"llvm.loop.unconditional_stores.enable"}
!14 = distinct !{!14, !12}
!15 = distinct !{!15, !12, !13}
