; What a loop says of itself, "#pragma loopopt split" and "nosplit" in Clang:
; with "only-marked", as the pass is in the default pipeline, the loop that
; asks for it is split and no other; a loop that refuses is never split.
;
; RUN: opt -passes='loop-split<only-marked>,verify' -S %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MARKED
; RUN: opt -passes='loop-split,verify' -S %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,ALL

; CHECK-LABEL: define i32 @marked(
; CHECK: while.body.split:

; CHECK-LABEL: define i32 @unmarked(
; MARKED-NOT: while.body.split:
; ALL: while.body.split:

; CHECK-LABEL: define i32 @refused(
; CHECK-NOT: while.body.split:

define i32 @marked(i32 %n, i32 %k) {
entry:
  %cmp7 = icmp sgt i32 %n, 0
  br i1 %cmp7, label %while.body, label %while.end

while.body:                                       ; preds = %entry, %if.end
  %blend.010 = phi i32 [ %blend.1, %if.end ], [ 1, %entry ]
  %k.addr.09 = phi i32 [ %k.addr.1, %if.end ], [ %k, %entry ]
  %n.addr.08 = phi i32 [ %dec, %if.end ], [ %n, %entry ]
  %mul = mul nsw i32 %blend.010, %n.addr.08
  %dec = add nsw i32 %n.addr.08, -1
  %cmp1 = icmp sgt i32 %k.addr.09, 1
  br i1 %cmp1, label %if.then, label %if.end

if.then:                                          ; preds = %while.body
  %div = sdiv i32 %mul, %k.addr.09
  %dec2 = add nsw i32 %k.addr.09, -1
  br label %if.end

if.end:                                           ; preds = %if.then, %while.body
  %k.addr.1 = phi i32 [ %dec2, %if.then ], [ %k.addr.09, %while.body ]
  %blend.1 = phi i32 [ %div, %if.then ], [ %mul, %while.body ]
  %cmp = icmp sgt i32 %n.addr.08, 1
  br i1 %cmp, label %while.body, label %while.end, !llvm.loop !9

while.end:                                        ; preds = %if.end, %entry
  %blend.0.lcssa = phi i32 [ 1, %entry ], [ %blend.1, %if.end ]
  ret i32 %blend.0.lcssa
}

declare void @llvm.lifetime.start.p0(ptr captures(none))

declare void @llvm.lifetime.end.p0(ptr captures(none))

define i32 @unmarked(i32 %n, i32 %k) {
entry:
  %cmp7 = icmp sgt i32 %n, 0
  br i1 %cmp7, label %while.body, label %while.end

while.body:                                       ; preds = %entry, %if.end
  %blend.010 = phi i32 [ %blend.1, %if.end ], [ 1, %entry ]
  %k.addr.09 = phi i32 [ %k.addr.1, %if.end ], [ %k, %entry ]
  %n.addr.08 = phi i32 [ %dec, %if.end ], [ %n, %entry ]
  %mul = mul nsw i32 %blend.010, %n.addr.08
  %dec = add nsw i32 %n.addr.08, -1
  %cmp1 = icmp sgt i32 %k.addr.09, 1
  br i1 %cmp1, label %if.then, label %if.end

if.then:                                          ; preds = %while.body
  %div = sdiv i32 %mul, %k.addr.09
  %dec2 = add nsw i32 %k.addr.09, -1
  br label %if.end

if.end:                                           ; preds = %if.then, %while.body
  %k.addr.1 = phi i32 [ %dec2, %if.then ], [ %k.addr.09, %while.body ]
  %blend.1 = phi i32 [ %div, %if.then ], [ %mul, %while.body ]
  %cmp = icmp sgt i32 %n.addr.08, 1
  br i1 %cmp, label %while.body, label %while.end, !llvm.loop !12

while.end:                                        ; preds = %if.end, %entry
  %blend.0.lcssa = phi i32 [ 1, %entry ], [ %blend.1, %if.end ]
  ret i32 %blend.0.lcssa
}

define i32 @refused(i32 %n, i32 %k) {
entry:
  %cmp7 = icmp sgt i32 %n, 0
  br i1 %cmp7, label %while.body, label %while.end

while.body:                                       ; preds = %entry, %if.end
  %blend.010 = phi i32 [ %blend.1, %if.end ], [ 1, %entry ]
  %k.addr.09 = phi i32 [ %k.addr.1, %if.end ], [ %k, %entry ]
  %n.addr.08 = phi i32 [ %dec, %if.end ], [ %n, %entry ]
  %mul = mul nsw i32 %blend.010, %n.addr.08
  %dec = add nsw i32 %n.addr.08, -1
  %cmp1 = icmp sgt i32 %k.addr.09, 1
  br i1 %cmp1, label %if.then, label %if.end

if.then:                                          ; preds = %while.body
  %div = sdiv i32 %mul, %k.addr.09
  %dec2 = add nsw i32 %k.addr.09, -1
  br label %if.end

if.end:                                           ; preds = %if.then, %while.body
  %k.addr.1 = phi i32 [ %dec2, %if.then ], [ %k.addr.09, %while.body ]
  %blend.1 = phi i32 [ %div, %if.then ], [ %mul, %while.body ]
  %cmp = icmp sgt i32 %n.addr.08, 1
  br i1 %cmp, label %while.body, label %while.end, !llvm.loop !13

while.end:                                        ; preds = %if.end, %entry
  %blend.0.lcssa = phi i32 [ 1, %entry ], [ %blend.1, %if.end ]
  ret i32 %blend.0.lcssa
}

!4 = !{!5, !6, i64 0}
!5 = !{!"__libc_errno", !6, i64 0}
!6 = !{!"int", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = distinct !{!9, !10, !11}
!10 = !{!"llvm.loop.mustprogress"}
!11 = !{!"llvm.loop.split.enable"}
!12 = distinct !{!12, !10}
!13 = distinct !{!13, !10, !14}
!14 = !{!"llvm.loop.split.disable"}
