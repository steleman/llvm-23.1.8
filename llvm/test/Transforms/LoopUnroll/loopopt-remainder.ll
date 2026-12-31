; What a loop says of the iterations left over when it is unrolled at run
; time, "#pragma loopopt unroll_remainder(...)" and "unroll_min_trip(N)" in
; Clang, comes before the options.
;
; RUN: opt -passes='loop-unroll,verify' -unroll-runtime -unroll-count=8 -S %s \
; RUN:   | FileCheck %s
; The same loops with an option for every loop: each keeps its own layout.
; RUN: opt -passes='loop-unroll,verify' -unroll-runtime -unroll-count=8 \
; RUN:   -unroll-remainder-binary -S %s | FileCheck %s --check-prefix=OWN

; Unrolled by two, the remainder is one iteration and no loop; with a least
; trip count it runs every loop that is shorter than that, and stays one.
; RUN: opt -passes='loop-unroll,verify' -unroll-runtime -unroll-count=2 -S %s \
; RUN:   | FileCheck %s --check-prefix=TWO

; TWO-LABEL: define void @plain(
; TWO-NOT: label %for.body.epil, label
; TWO-LABEL: define void @min_trip(
; TWO: icmp ult i32 %{{.*}}, 31
; TWO: br i1 {{.*}}, label %for.body.epil, label

; A remainder loop.
; CHECK-LABEL: define void @plain(
; CHECK: for.body.epil:
; CHECK: br i1 {{.*}}, label %for.body.epil, label

; CHECK-LABEL: define void @layout_loop(
; CHECK: for.body.epil:
; CHECK: br i1 {{.*}}, label %for.body.epil, label
; OWN-LABEL: define void @layout_loop(
; OWN: br i1 {{.*}}, label %for.body.epil, label

; Seven iterations with a test after each.
; CHECK-LABEL: define void @layout_chain(
; CHECK: for.body.epil.6:
; CHECK-NOT: label %for.body.epil,
; OWN-LABEL: define void @layout_chain(
; OWN: for.body.epil.6:

; Blocks of four, two and one iterations.
; CHECK-LABEL: define void @layout_binary(
; CHECK: for.body.epil.epil.2:
; CHECK-NOT: for.body.epil.6:

; Seven iterations entered through a switch.
; CHECK-LABEL: define void @layout_table(
; CHECK: switch i32
; OWN-LABEL: define void @layout_table(
; OWN: switch i32

; The unrolled loop is entered for 32 iterations or more.
; CHECK-LABEL: define void @min_trip(
; CHECK: icmp ult i32 %{{.*}}, 31
; CHECK: br i1 {{.*}}, label %for.body.epil, label

define void @plain(ptr %x, i32 %n) {
entry:
  %cmp5 = icmp sgt i32 %n, 0
  br i1 %cmp5, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.06 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.06 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %x, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %0, 3
  %add = add nsw i32 %mul, 1
  store i32 %add, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.06, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !10

for.end:                                          ; preds = %for.body, %entry
  ret void
}

declare void @llvm.lifetime.start.p0(ptr captures(none))

declare void @llvm.lifetime.end.p0(ptr captures(none))

define void @layout_loop(ptr %x, i32 %n) {
entry:
  %cmp5 = icmp sgt i32 %n, 0
  br i1 %cmp5, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.06 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.06 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %x, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %0, 3
  %add = add nsw i32 %mul, 1
  store i32 %add, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.06, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !12

for.end:                                          ; preds = %for.body, %entry
  ret void
}

define void @layout_chain(ptr %x, i32 %n) {
entry:
  %cmp5 = icmp sgt i32 %n, 0
  br i1 %cmp5, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.06 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.06 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %x, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %0, 3
  %add = add nsw i32 %mul, 1
  store i32 %add, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.06, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !14

for.end:                                          ; preds = %for.body, %entry
  ret void
}

define void @layout_binary(ptr %x, i32 %n) {
entry:
  %cmp5 = icmp sgt i32 %n, 0
  br i1 %cmp5, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.06 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.06 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %x, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %0, 3
  %add = add nsw i32 %mul, 1
  store i32 %add, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.06, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !16

for.end:                                          ; preds = %for.body, %entry
  ret void
}

define void @layout_table(ptr %x, i32 %n) {
entry:
  %cmp5 = icmp sgt i32 %n, 0
  br i1 %cmp5, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.06 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.06 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %x, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %0, 3
  %add = add nsw i32 %mul, 1
  store i32 %add, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.06, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !18

for.end:                                          ; preds = %for.body, %entry
  ret void
}

define void @min_trip(ptr %x, i32 %n) {
entry:
  %cmp5 = icmp sgt i32 %n, 0
  br i1 %cmp5, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.06 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %idxprom = zext nneg i32 %i.06 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %x, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %0, 3
  %add = add nsw i32 %mul, 1
  store i32 %add, ptr %arrayidx, align 4
  %inc = add nuw nsw i32 %i.06, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end, !llvm.loop !20

for.end:                                          ; preds = %for.body, %entry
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
!12 = distinct !{!12, !11, !13}
!13 = !{!"llvm.loop.unroll.remainder", !"loop"}
!14 = distinct !{!14, !11, !15}
!15 = !{!"llvm.loop.unroll.remainder", !"chain"}
!16 = distinct !{!16, !11, !17}
!17 = !{!"llvm.loop.unroll.remainder", !"binary"}
!18 = distinct !{!18, !11, !19}
!19 = !{!"llvm.loop.unroll.remainder", !"table"}
!20 = distinct !{!20, !11, !21}
!21 = !{!"llvm.loop.unroll.runtime.min_trip", i32 32}
