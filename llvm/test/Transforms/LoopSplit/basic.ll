; Loop splitting: a loop with a test that goes one way for good, once it
; has gone that way, is made into two, the second without the test.
;
;   stays_false: two tests, each of which stays false once it is false; by
;                now they are the conditions of selects. Three splits, and
;                no select is left.
;   stays_true:  a flag that is only ever set.
;   changes:     the test follows a value that alternates. Not split.
;   memory:      the test depends on memory that the loop writes. Not split.
;
; RUN: opt -passes='loop-split,verify' -pass-remarks=loop-split \
; RUN:   -disable-output %s 2>&1 | FileCheck %s --check-prefix=REMARK
; RUN: opt -passes='loop-split,verify' -S %s | FileCheck %s
; Not more than the limit.
; RUN: opt -passes='loop-split,verify' -loop-split-max-splits=1 \
; RUN:   -pass-remarks=loop-split -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ONCE

; REMARK-COUNT-4: loop split on a test that stays false once it is
; ONCE-COUNT-2: loop split on a test that stays false once it is

; CHECK-LABEL: define {{.*}}@stays_false(
; CHECK-NOT: select
; CHECK: while.body.split:
; CHECK-NOT: select
; CHECK-LABEL: define {{.*}}@stays_true(
; CHECK: .split:
; CHECK-LABEL: define {{.*}}@changes(
; CHECK-NOT: .split:
; CHECK-LABEL: define {{.*}}@memory(
; CHECK-NOT: .split:

target triple = "x86_64-unknown-linux-gnu"

; Function Attrs: nounwind uwtable
define dso_local double @stays_false(i32 noundef %nn, i32 noundef %kn, i32 noundef %nkn) {
entry:
  %cmp10 = icmp sgt i32 %nn, 0
  br i1 %cmp10, label %while.body.preheader, label %while.end

while.body.preheader:                             ; preds = %entry
  br label %while.body

while.body:                                       ; preds = %while.body.preheader, %while.body
  %blend.014 = phi double [ %blend.2, %while.body ], [ 1.000000e+00, %while.body.preheader ]
  %nkn.addr.013 = phi i32 [ %nkn.addr.1, %while.body ], [ %nkn, %while.body.preheader ]
  %kn.addr.012 = phi i32 [ %kn.addr.1, %while.body ], [ %kn, %while.body.preheader ]
  %nn.addr.011 = phi i32 [ %dec, %while.body ], [ %nn, %while.body.preheader ]
  %conv = uitofp nneg i32 %nn.addr.011 to double
  %mul = fmul double %blend.014, %conv
  %dec = add nsw i32 %nn.addr.011, -1
  %cmp1 = icmp sgt i32 %kn.addr.012, 1
  %conv3 = sitofp i32 %kn.addr.012 to double
  %div = fdiv double %mul, %conv3
  %dec4 = sext i1 %cmp1 to i32
  %kn.addr.1 = add nsw i32 %kn.addr.012, %dec4
  %blend.1 = select i1 %cmp1, double %div, double %mul
  %cmp5 = icmp sgt i32 %nkn.addr.013, 1
  %conv8 = sitofp i32 %nkn.addr.013 to double
  %div9 = fdiv double %blend.1, %conv8
  %dec10 = sext i1 %cmp5 to i32
  %nkn.addr.1 = add nsw i32 %nkn.addr.013, %dec10
  %blend.2 = select i1 %cmp5, double %div9, double %blend.1
  %cmp = icmp sgt i32 %nn.addr.011, 1
  br i1 %cmp, label %while.body, label %while.end.loopexit

while.end.loopexit:                               ; preds = %while.body
  %blend.2.lcssa = phi double [ %blend.2, %while.body ]
  br label %while.end

while.end:                                        ; preds = %while.end.loopexit, %entry
  %blend.0.lcssa = phi double [ 1.000000e+00, %entry ], [ %blend.2.lcssa, %while.end.loopexit ]
  ret double %blend.0.lcssa
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(ptr captures(none))

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(ptr captures(none))

; Function Attrs: nounwind uwtable
define dso_local i64 @stays_true(ptr noundef %a, i64 noundef %n, i64 noundef %key) {
entry:
  %cmp6 = icmp sgt i64 %n, 0
  br i1 %cmp6, label %for.body.preheader, label %for.end

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.body:                                         ; preds = %for.body.preheader, %for.inc
  %i.09 = phi i64 [ %inc, %for.inc ], [ 0, %for.body.preheader ]
  %s.08 = phi i64 [ %s.1, %for.inc ], [ 0, %for.body.preheader ]
  %found.07 = phi i64 [ %found.1, %for.inc ], [ 0, %for.body.preheader ]
  %tobool.not = icmp eq i64 %found.07, 0
  br i1 %tobool.not, label %if.else, label %if.then

if.then:                                          ; preds = %for.body
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i.09
  %0 = load i64, ptr %arrayidx, align 8
  %add = add nsw i64 %s.08, %0
  br label %for.inc

if.else:                                          ; preds = %for.body
  %arrayidx1 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i.09
  %1 = load i64, ptr %arrayidx1, align 8
  %cmp2 = icmp eq i64 %1, %key
  %spec.select = select i1 %cmp2, i64 1, i64 %found.07
  br label %for.inc

for.inc:                                          ; preds = %if.then, %if.else
  %found.1 = phi i64 [ %found.07, %if.then ], [ %spec.select, %if.else ]
  %s.1 = phi i64 [ %add, %if.then ], [ %s.08, %if.else ]
  %inc = add nuw nsw i64 %i.09, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.end.loopexit

for.end.loopexit:                                 ; preds = %for.inc
  %s.1.lcssa = phi i64 [ %s.1, %for.inc ]
  br label %for.end

for.end:                                          ; preds = %for.end.loopexit, %entry
  %s.0.lcssa = phi i64 [ 0, %entry ], [ %s.1.lcssa, %for.end.loopexit ]
  ret i64 %s.0.lcssa
}

; Function Attrs: nounwind uwtable
define dso_local i64 @changes(ptr noundef %a, i64 noundef %n) {
entry:
  %cmp8 = icmp sgt i64 %n, 0
  br i1 %cmp8, label %for.body.preheader, label %for.end

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.body:                                         ; preds = %for.body.preheader, %for.inc
  %i.011 = phi i64 [ %inc, %for.inc ], [ 0, %for.body.preheader ]
  %sign.010 = phi i64 [ %sub3, %for.inc ], [ 1, %for.body.preheader ]
  %s.09 = phi i64 [ %s.1, %for.inc ], [ 0, %for.body.preheader ]
  %cmp1 = icmp sgt i64 %sign.010, 0
  br i1 %cmp1, label %if.then, label %if.else

if.then:                                          ; preds = %for.body
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i.011
  %0 = load i64, ptr %arrayidx, align 8
  %add = add nsw i64 %s.09, %0
  br label %for.inc

if.else:                                          ; preds = %for.body
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i.011
  %1 = load i64, ptr %arrayidx2, align 8
  %sub = sub nsw i64 %s.09, %1
  br label %for.inc

for.inc:                                          ; preds = %if.then, %if.else
  %s.1 = phi i64 [ %add, %if.then ], [ %sub, %if.else ]
  %sub3 = sub nsw i64 0, %sign.010
  %inc = add nuw nsw i64 %i.011, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.end.loopexit

for.end.loopexit:                                 ; preds = %for.inc
  %s.1.lcssa = phi i64 [ %s.1, %for.inc ]
  br label %for.end

for.end:                                          ; preds = %for.end.loopexit, %entry
  %s.0.lcssa = phi i64 [ 0, %entry ], [ %s.1.lcssa, %for.end.loopexit ]
  ret i64 %s.0.lcssa
}

; Function Attrs: nounwind uwtable
define dso_local void @memory(ptr noundef %a, i64 noundef %n, ptr noundef %flag) {
entry:
  %cmp6 = icmp sgt i64 %n, 0
  br i1 %cmp6, label %for.body.preheader, label %for.end

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.body:                                         ; preds = %for.body.preheader, %for.inc
  %i.07 = phi i64 [ %inc, %for.inc ], [ 0, %for.body.preheader ]
  %0 = load i64, ptr %flag, align 8
  %tobool.not = icmp eq i64 %0, 0
  br i1 %tobool.not, label %if.else, label %if.then

if.then:                                          ; preds = %for.body
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i.07
  store i64 0, ptr %arrayidx, align 8
  br label %for.inc

if.else:                                          ; preds = %for.body
  %arrayidx1 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i.07
  %1 = load i64, ptr %arrayidx1, align 8
  store i64 %1, ptr %flag, align 8
  br label %for.inc

for.inc:                                          ; preds = %if.then, %if.else
  %inc = add nuw nsw i64 %i.07, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.end.loopexit

for.end.loopexit:                                 ; preds = %for.inc
  br label %for.end

for.end:                                          ; preds = %for.end.loopexit, %entry
  ret void
}



