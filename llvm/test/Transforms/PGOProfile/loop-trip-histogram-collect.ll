; RUN: opt < %s -S -passes=loop-trip-profile-collect | FileCheck %s

; The switch that was put on the way out of the loop has the counts of its
; edges from the profile: the first weight is that of the block where
; everything else goes, 64 and above, and the others are those of 0, 1, ...
; 31 and of 32 to 63 (10, 20, ... 320, and 320 again).  They become the histogram of the loop, in the order
; of the trip counts, and the switch, its blocks and the counter go.

; CHECK-LABEL: define i64 @while(
; CHECK-NOT:     %tc =
; CHECK-NOT:     %tc.next
; CHECK-NOT:     switch
; CHECK:         br label %header, !llvm.loop [[LOOP:![0-9]+]]
; CHECK:       tc.exit:
; CHECK-NEXT:    br label %tc.join
; CHECK-NOT:   tc.0:
; CHECK:       [[LOOP]] = distinct !{[[LOOP]], [[HIST:![0-9]+]]}
; CHECK:       [[HIST]] = !{!"llvm.loop.trip_histogram", i64 10, i64 20, i64 30, {{.*}}i64 310, i64 320, i64 320, i64 640}

define i64 @while(ptr %p, i64 %n, i64 %h) {
entry:
  br label %header

header:                                           ; preds = %body, %entry
  %tc = phi i64 [ %tc.next, %body ], [ 0, %entry ]
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  %acc = phi i64 [ %h, %entry ], [ %mul, %body ]
  %c = icmp slt i64 %i, %n
  br i1 %c, label %body, label %tc.exit

body:                                             ; preds = %header
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %gep, align 1
  %z = zext i8 %v to i64
  %x = xor i64 %acc, %z
  %mul = mul i64 %x, 1099511628211
  %inc = add nuw nsw i64 %i, 1
  %tc.next = add i64 %tc, 1
  br label %header

tc.exit:                                          ; preds = %header
  %0 = icmp ult i64 %tc, 64
  %1 = select i1 %0, i64 32, i64 33
  %2 = icmp ult i64 %tc, 32
  %tc.bucket = select i1 %2, i64 %tc, i64 %1
  switch i64 %tc.bucket, label %tc.over [
    i64 0, label %tc.0
    i64 1, label %tc.1
    i64 2, label %tc.2
    i64 3, label %tc.3
    i64 4, label %tc.4
    i64 5, label %tc.5
    i64 6, label %tc.6
    i64 7, label %tc.7
    i64 8, label %tc.8
    i64 9, label %tc.9
    i64 10, label %tc.10
    i64 11, label %tc.11
    i64 12, label %tc.12
    i64 13, label %tc.13
    i64 14, label %tc.14
    i64 15, label %tc.15
    i64 16, label %tc.16
    i64 17, label %tc.17
    i64 18, label %tc.18
    i64 19, label %tc.19
    i64 20, label %tc.20
    i64 21, label %tc.21
    i64 22, label %tc.22
    i64 23, label %tc.23
    i64 24, label %tc.24
    i64 25, label %tc.25
    i64 26, label %tc.26
    i64 27, label %tc.27
    i64 28, label %tc.28
    i64 29, label %tc.29
    i64 30, label %tc.30
    i64 31, label %tc.31
    i64 32, label %tc.32
  ], !loop.trip.ladder !0, !prof !9

tc.over:                                          ; preds = %tc.exit
  br label %tc.join

tc.0:                                             ; preds = %tc.exit
  br label %tc.join

tc.1:                                             ; preds = %tc.exit
  br label %tc.join

tc.2:                                             ; preds = %tc.exit
  br label %tc.join

tc.3:                                             ; preds = %tc.exit
  br label %tc.join

tc.4:                                             ; preds = %tc.exit
  br label %tc.join

tc.5:                                             ; preds = %tc.exit
  br label %tc.join

tc.6:                                             ; preds = %tc.exit
  br label %tc.join

tc.7:                                             ; preds = %tc.exit
  br label %tc.join

tc.8:                                             ; preds = %tc.exit
  br label %tc.join

tc.9:                                             ; preds = %tc.exit
  br label %tc.join

tc.10:                                            ; preds = %tc.exit
  br label %tc.join

tc.11:                                            ; preds = %tc.exit
  br label %tc.join

tc.12:                                            ; preds = %tc.exit
  br label %tc.join

tc.13:                                            ; preds = %tc.exit
  br label %tc.join

tc.14:                                            ; preds = %tc.exit
  br label %tc.join

tc.15:                                            ; preds = %tc.exit
  br label %tc.join

tc.16:                                            ; preds = %tc.exit
  br label %tc.join

tc.17:                                            ; preds = %tc.exit
  br label %tc.join

tc.18:                                            ; preds = %tc.exit
  br label %tc.join

tc.19:                                            ; preds = %tc.exit
  br label %tc.join

tc.20:                                            ; preds = %tc.exit
  br label %tc.join

tc.21:                                            ; preds = %tc.exit
  br label %tc.join

tc.22:                                            ; preds = %tc.exit
  br label %tc.join

tc.23:                                            ; preds = %tc.exit
  br label %tc.join

tc.24:                                            ; preds = %tc.exit
  br label %tc.join

tc.25:                                            ; preds = %tc.exit
  br label %tc.join

tc.26:                                            ; preds = %tc.exit
  br label %tc.join

tc.27:                                            ; preds = %tc.exit
  br label %tc.join

tc.28:                                            ; preds = %tc.exit
  br label %tc.join

tc.29:                                            ; preds = %tc.exit
  br label %tc.join

tc.30:                                            ; preds = %tc.exit
  br label %tc.join

tc.31:                                            ; preds = %tc.exit
  br label %tc.join

tc.32:                                            ; preds = %tc.exit
  br label %tc.join

tc.join:                                          ; preds = %tc.32, %tc.31, %tc.30, %tc.29, %tc.28, %tc.27, %tc.26, %tc.25, %tc.24, %tc.23, %tc.22, %tc.21, %tc.20, %tc.19, %tc.18, %tc.17, %tc.16, %tc.15, %tc.14, %tc.13, %tc.12, %tc.11, %tc.10, %tc.9, %tc.8, %tc.7, %tc.6, %tc.5, %tc.4, %tc.3, %tc.2, %tc.1, %tc.0, %tc.over
  br label %exit

exit:                                             ; preds = %tc.join
  ret i64 %acc
}

!0 = !{}
!9 = !{!"branch_weights", i32 640, i32 10, i32 20, i32 30, i32 40, i32 50, i32 60, i32 70, i32 80, i32 90, i32 100, i32 110, i32 120, i32 130, i32 140, i32 150, i32 160, i32 170, i32 180, i32 190, i32 200, i32 210, i32 220, i32 230, i32 240, i32 250, i32 260, i32 270, i32 280, i32 290, i32 300, i32 310, i32 320, i32 320}
