; "#pragma loopopt fuse" and "nofuse" in Clang are attributes of the
; function that holds the loops. A function with "loopopt-nofuse" keeps its
; loops apart, and where some function of the program has "loopopt-fuse",
; only the loops of the functions that have it are fused.
;
; RUN: opt -passes='loop-fusion,verify' -S %s | FileCheck %s --check-prefixes=CHECK,SELECT
; Without "loopopt-fuse" anywhere, the function with nothing is taken too.
; RUN: sed 's/ "loopopt-fuse"//' %s | opt -passes='loop-fusion,verify' -S \
; RUN:   | FileCheck %s --check-prefixes=CHECK,ALL

; CHECK-LABEL: define void @plain(
; SELECT: for.body5:
; ALL-NOT: for.body5:

; CHECK-LABEL: define void @fuse(
; CHECK-NOT: for.body5:

; CHECK-LABEL: define void @nofuse(
; CHECK: for.body5:

define void @plain(ptr noalias %a, ptr noalias %b, i32 %n) {
entry:
  %cmp9 = icmp sgt i32 %n, 0
  br i1 %cmp9, label %for.body, label %for.cond2.preheader

for.cond2.preheader:                              ; preds = %for.body, %entry
  %cmp311 = icmp sgt i32 %n, 0
  br i1 %cmp311, label %for.body5, label %for.end12

for.body:                                         ; preds = %entry, %for.body
  %i.010 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.010 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %idxprom
  store i32 %i.010, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.010, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.cond2.preheader, !llvm.loop !10

for.body5:                                        ; preds = %for.cond2.preheader, %for.body5
  %i1.012 = phi i32 [ %inc11, %for.body5 ], [ 0, %for.cond2.preheader ]
  %idxprom6 = zext nneg i32 %i1.012 to i64
  %arrayidx7 = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %idxprom6
  %0 = load i32, ptr %arrayidx7, align 4
  %add = add nsw i32 %0, 1
  %arrayidx9 = getelementptr inbounds nuw [4 x i8], ptr %b, i64 %idxprom6
  store i32 %add, ptr %arrayidx9, align 4
  %inc11 = add nuw nsw i32 %i1.012, 1
  %cmp3 = icmp slt i32 %inc11, %n
  br i1 %cmp3, label %for.body5, label %for.end12, !llvm.loop !12

for.end12:                                        ; preds = %for.body5, %for.cond2.preheader
  ret void
}

declare void @llvm.lifetime.start.p0(ptr captures(none))

declare void @llvm.lifetime.end.p0(ptr captures(none))

define void @fuse(ptr noalias %a, ptr noalias %b, i32 %n) "loopopt-fuse" {
entry:
  %cmp9 = icmp sgt i32 %n, 0
  br i1 %cmp9, label %for.body, label %for.cond2.preheader

for.cond2.preheader:                              ; preds = %for.body, %entry
  %cmp311 = icmp sgt i32 %n, 0
  br i1 %cmp311, label %for.body5, label %for.end12

for.body:                                         ; preds = %entry, %for.body
  %i.010 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.010 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %idxprom
  store i32 %i.010, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.010, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.cond2.preheader, !llvm.loop !13

for.body5:                                        ; preds = %for.cond2.preheader, %for.body5
  %i1.012 = phi i32 [ %inc11, %for.body5 ], [ 0, %for.cond2.preheader ]
  %idxprom6 = zext nneg i32 %i1.012 to i64
  %arrayidx7 = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %idxprom6
  %0 = load i32, ptr %arrayidx7, align 4
  %add = add nsw i32 %0, 1
  %arrayidx9 = getelementptr inbounds nuw [4 x i8], ptr %b, i64 %idxprom6
  store i32 %add, ptr %arrayidx9, align 4
  %inc11 = add nuw nsw i32 %i1.012, 1
  %cmp3 = icmp slt i32 %inc11, %n
  br i1 %cmp3, label %for.body5, label %for.end12, !llvm.loop !14

for.end12:                                        ; preds = %for.body5, %for.cond2.preheader
  ret void
}

define void @nofuse(ptr noalias %a, ptr noalias %b, i32 %n) "loopopt-nofuse" {
entry:
  %cmp9 = icmp sgt i32 %n, 0
  br i1 %cmp9, label %for.body, label %for.cond2.preheader

for.cond2.preheader:                              ; preds = %for.body, %entry
  %cmp311 = icmp sgt i32 %n, 0
  br i1 %cmp311, label %for.body5, label %for.end12

for.body:                                         ; preds = %entry, %for.body
  %i.010 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.010 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %idxprom
  store i32 %i.010, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.010, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.cond2.preheader, !llvm.loop !15

for.body5:                                        ; preds = %for.cond2.preheader, %for.body5
  %i1.012 = phi i32 [ %inc11, %for.body5 ], [ 0, %for.cond2.preheader ]
  %idxprom6 = zext nneg i32 %i1.012 to i64
  %arrayidx7 = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %idxprom6
  %0 = load i32, ptr %arrayidx7, align 4
  %add = add nsw i32 %0, 1
  %arrayidx9 = getelementptr inbounds nuw [4 x i8], ptr %b, i64 %idxprom6
  store i32 %add, ptr %arrayidx9, align 4
  %inc11 = add nuw nsw i32 %i1.012, 1
  %cmp3 = icmp slt i32 %inc11, %n
  br i1 %cmp3, label %for.body5, label %for.end12, !llvm.loop !16

for.end12:                                        ; preds = %for.body5, %for.cond2.preheader
  ret void
}

!4 = !{!5, !6, i64 0}
!5 = !{!"__libc_errno", !6, i64 0}
!6 = !{!"int", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!6, !6, i64 0}
!10 = distinct !{!10, !11}
!11 = !{!"llvm.loop.mustprogress"}
!12 = distinct !{!12, !11}
!13 = distinct !{!13, !11}
!14 = distinct !{!14, !11}
!15 = distinct !{!15, !11}
!16 = distinct !{!16, !11}
