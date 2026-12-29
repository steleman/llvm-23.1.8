; RUN: opt < %s -S -passes=array-remapping | FileCheck %s

; Two arrays that change places in a loop are remapped together: what goes
; into the PHIs is counted in elements, and so is what comes out.  The
; second pointer is moved over a margin of five records of two floats and
; back.

declare noalias ptr @malloc(i64)
declare void @free(ptr)

define void @steps(i64 %n) {
; CHECK-LABEL: define void @steps(
; CHECK:         %a = call noalias ptr @malloc(i64 1600)
; CHECK:         %b = call noalias ptr @malloc(i64 1600)
; CHECK:         [[BM:%.*]] = getelementptr i8, ptr %b, i64 20
; CHECK:       outer:
; CHECK:         %src = phi ptr [ %a, %entry ], [ %dst, %outer.latch ]
; CHECK:         %dst = phi ptr [ [[BM]], %entry ], [ %src, %outer.latch ]
; CHECK:       inner:
; A record is two floats, 200 of them: the second float of record j is at
; 4 * (200 + j).
; CHECK:         [[J4:%.*]] = shl {{.*}}i64 %j, 2
; CHECK:         [[O:%.*]] = add {{.*}}i64 [[J4]], 800
; CHECK:         [[PS:%.*]] = getelementptr i8, ptr %src, i64 [[O]]
; CHECK:         %v = load float, ptr [[PS]], align 4
; CHECK:         [[PD:%.*]] = getelementptr i8, ptr %dst, i64 [[J4]]
; CHECK:         store float %v, ptr [[PD]], align 4
entry:
  %a = call noalias ptr @malloc(i64 1600)
  %b = call noalias ptr @malloc(i64 1600)
  %bm = getelementptr inbounds i8, ptr %b, i64 40
  br label %outer

outer:
  %t = phi i64 [ 0, %entry ], [ %t.next, %outer.latch ]
  %src = phi ptr [ %a, %entry ], [ %dst, %outer.latch ]
  %dst = phi ptr [ %bm, %entry ], [ %src, %outer.latch ]
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %j2 = shl nuw nsw i64 %j, 1
  %j21 = or disjoint i64 %j2, 1
  %ps = getelementptr inbounds float, ptr %src, i64 %j21
  %v = load float, ptr %ps, align 4
  %pd = getelementptr inbounds float, ptr %dst, i64 %j2
  store float %v, ptr %pd, align 4
  %j.next = add nuw nsw i64 %j, 1
  %jdone = icmp eq i64 %j.next, 100
  br i1 %jdone, label %outer.latch, label %inner

outer.latch:
  %t.next = add nuw nsw i64 %t, 1
  %tdone = icmp eq i64 %t.next, %n
  br i1 %tdone, label %exit, label %outer

exit:
  ret void
}
