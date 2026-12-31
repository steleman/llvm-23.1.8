; What a loop says of loop unfolding, "#pragma loopopt unfold" and
; "nounfold" in Clang. The loops are Fig. 6 of Song, Kavi and Cytron: one
; iteration makes "wrap" invariant, and peeling for that is the default; a
; second makes "j" the counter of two iterations before, and that one is
; peeled only with unfolding.
;
; RUN: opt -passes='loop-unroll,verify' -S %s | FileCheck %s --check-prefixes=CHECK,OFF
; RUN: opt -passes='loop-unroll,verify' -loop-unfolding -S %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,ON

; CHECK-LABEL: define void @unfold(
; CHECK: for.body.peel2:

; CHECK-LABEL: define void @plain(
; OFF-NOT: for.body.peel2:
; ON: for.body.peel2:

; CHECK-LABEL: define void @nounfold(
; CHECK-NOT: for.body.peel2:

define void @unfold(ptr noalias %a, ptr noalias %b, ptr noalias %c, i32 %n, i32 %j, i32 %wrap) {
entry:
  %cmp11 = icmp sgt i32 %n, 2
  br i1 %cmp11, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.014 = phi i32 [ %inc, %for.body ], [ 2, %entry ]
  %wrap.addr.013 = phi i32 [ 1, %for.body ], [ %wrap, %entry ]
  %j.addr.012 = phi i32 [ %sub, %for.body ], [ %j, %entry ]
  %idxprom = zext nneg i32 %i.014 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %idxprom1 = sext i32 %j.addr.012 to i64
  %arrayidx2 = getelementptr inbounds [8 x i8], ptr %b, i64 %idxprom1
  %1 = load double, ptr %arrayidx2, align 8
  %add = fadd double %0, %1
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom
  store double %add, ptr %arrayidx4, align 8
  %arrayidx6 = getelementptr inbounds [8 x i8], ptr %c, i64 %idxprom1
  %2 = load double, ptr %arrayidx6, align 8
  %3 = load double, ptr %arrayidx, align 8
  %mul = fmul double %2, %3
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %c, i64 %idxprom
  store double %mul, ptr %arrayidx10, align 8
  %sub = sub nsw i32 %i.014, %wrap.addr.013
  %inc = add nuw nsw i32 %i.014, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !11

for.end:                                          ; preds = %for.body, %entry
  ret void
}

declare void @llvm.lifetime.start.p0(ptr captures(none))

declare void @llvm.lifetime.end.p0(ptr captures(none))

define void @plain(ptr noalias %a, ptr noalias %b, ptr noalias %c, i32 %n, i32 %j, i32 %wrap) {
entry:
  %cmp11 = icmp sgt i32 %n, 2
  br i1 %cmp11, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.014 = phi i32 [ %inc, %for.body ], [ 2, %entry ]
  %wrap.addr.013 = phi i32 [ 1, %for.body ], [ %wrap, %entry ]
  %j.addr.012 = phi i32 [ %sub, %for.body ], [ %j, %entry ]
  %idxprom = zext nneg i32 %i.014 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %idxprom1 = sext i32 %j.addr.012 to i64
  %arrayidx2 = getelementptr inbounds [8 x i8], ptr %b, i64 %idxprom1
  %1 = load double, ptr %arrayidx2, align 8
  %add = fadd double %0, %1
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom
  store double %add, ptr %arrayidx4, align 8
  %arrayidx6 = getelementptr inbounds [8 x i8], ptr %c, i64 %idxprom1
  %2 = load double, ptr %arrayidx6, align 8
  %3 = load double, ptr %arrayidx, align 8
  %mul = fmul double %2, %3
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %c, i64 %idxprom
  store double %mul, ptr %arrayidx10, align 8
  %sub = sub nsw i32 %i.014, %wrap.addr.013
  %inc = add nuw nsw i32 %i.014, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !14

for.end:                                          ; preds = %for.body, %entry
  ret void
}

define void @nounfold(ptr noalias %a, ptr noalias %b, ptr noalias %c, i32 %n, i32 %j, i32 %wrap) {
entry:
  %cmp11 = icmp sgt i32 %n, 2
  br i1 %cmp11, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.014 = phi i32 [ %inc, %for.body ], [ 2, %entry ]
  %wrap.addr.013 = phi i32 [ 1, %for.body ], [ %wrap, %entry ]
  %j.addr.012 = phi i32 [ %sub, %for.body ], [ %j, %entry ]
  %idxprom = zext nneg i32 %i.014 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %idxprom1 = sext i32 %j.addr.012 to i64
  %arrayidx2 = getelementptr inbounds [8 x i8], ptr %b, i64 %idxprom1
  %1 = load double, ptr %arrayidx2, align 8
  %add = fadd double %0, %1
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom
  store double %add, ptr %arrayidx4, align 8
  %arrayidx6 = getelementptr inbounds [8 x i8], ptr %c, i64 %idxprom1
  %2 = load double, ptr %arrayidx6, align 8
  %3 = load double, ptr %arrayidx, align 8
  %mul = fmul double %2, %3
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %c, i64 %idxprom
  store double %mul, ptr %arrayidx10, align 8
  %sub = sub nsw i32 %i.014, %wrap.addr.013
  %inc = add nuw nsw i32 %i.014, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !15

for.end:                                          ; preds = %for.body, %entry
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
!13 = !{!"llvm.loop.unfold.enable"}
!14 = distinct !{!14, !12}
!15 = distinct !{!15, !12, !16}
!16 = !{!"llvm.loop.unfold.disable"}
