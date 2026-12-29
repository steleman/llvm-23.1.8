; Loop unfolding (-loop-unfolding): peeling the iterations after which the
; variables that a loop carries are invariant or linear in its counter.
;
;   idx:         j is i - 2 after two iterations (wrap is 1 after one).
;                Without the option one iteration is peeled, for wrap.
;   conditional: k is assigned under a test on t, which is invariant after
;                two iterations; k is after three, and its phi node is gone
;                from the loop that remains.
;   changing:    k is assigned under a test on the counter, which never
;                stops changing: nothing is peeled.
;
; RUN: opt -passes=loop-unroll -loop-unfolding -pass-remarks=loop-unroll \
; RUN:   -disable-output %s 2>&1 | FileCheck %s --check-prefix=UNFOLD
; RUN: opt -passes=loop-unroll -pass-remarks=loop-unroll \
; RUN:   -disable-output %s 2>&1 | FileCheck %s --check-prefix=DEFAULT
; RUN: opt -passes=loop-unroll -loop-unfolding -S %s | FileCheck %s --check-prefix=IR

; UNFOLD: peeled loop by 2 iterations
; UNFOLD: peeled loop by 3 iterations
; UNFOLD-NOT: peeled loop

; DEFAULT: peeled loop by 1 iterations
; DEFAULT: peeled loop by 2 iterations
; DEFAULT-NOT: peeled loop

; IR-LABEL: define {{.*}}@conditional(
; IR: for.body:
; IR-NEXT: %i.{{[0-9]+}} = phi i32
; IR-NOT: phi
; IR: br i1
; IR-LABEL: define {{.*}}@changing(
; IR-NOT: body.peel

target triple = "x86_64-unknown-linux-gnu"

; Function Attrs: nounwind uwtable
define dso_local void @idx(ptr noalias noundef %a, ptr noalias noundef %b, i32 noundef %n, i32 noundef %j, i32 noundef %wrap) {
entry:
  %cmp6 = icmp sgt i32 %n, 2
  br i1 %cmp6, label %for.body.preheader, label %for.end

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.body:                                         ; preds = %for.body.preheader, %for.body
  %i.09 = phi i32 [ %inc, %for.body ], [ 2, %for.body.preheader ]
  %wrap.addr.08 = phi i32 [ 1, %for.body ], [ %wrap, %for.body.preheader ]
  %j.addr.07 = phi i32 [ %sub, %for.body ], [ %j, %for.body.preheader ]
  %idxprom = zext nneg i32 %i.09 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %idxprom1 = sext i32 %j.addr.07 to i64
  %arrayidx2 = getelementptr inbounds [8 x i8], ptr %b, i64 %idxprom1
  %1 = load double, ptr %arrayidx2, align 8
  %add = fadd double %0, %1
  %idxprom3 = zext nneg i32 %i.09 to i64
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom3
  store double %add, ptr %arrayidx4, align 8
  %sub = sub nsw i32 %i.09, %wrap.addr.08
  %inc = add nuw nsw i32 %i.09, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %for.body, label %for.end.loopexit

for.end.loopexit:                                 ; preds = %for.body
  br label %for.end

for.end:                                          ; preds = %for.end.loopexit, %entry
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(ptr captures(none))

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(ptr captures(none))

; Function Attrs: nounwind uwtable
define dso_local void @conditional(ptr noalias noundef %a, ptr noalias noundef %q, i32 noundef %n, i32 noundef %k, i32 noundef %t, i32 noundef %z, i32 noundef %j, i32 noundef %d) {
entry:
  %cmp.not4 = icmp slt i32 %n, 1
  br i1 %cmp.not4, label %for.end, label %for.body.preheader

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.body:                                         ; preds = %for.body.preheader, %for.body
  %i.08 = phi i32 [ %inc, %for.body ], [ 1, %for.body.preheader ]
  %k.addr.07 = phi i32 [ %spec.select, %for.body ], [ %k, %for.body.preheader ]
  %t.addr.06 = phi i32 [ %add3, %for.body ], [ %t, %for.body.preheader ]
  %z.addr.05 = phi i32 [ 2, %for.body ], [ %z, %for.body.preheader ]
  %add = add nsw i32 %i.08, %k.addr.07
  %idxprom = sext i32 %add to i64
  %arrayidx = getelementptr inbounds [8 x i8], ptr %q, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %idxprom1 = zext nneg i32 %i.08 to i64
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom1
  store double %0, ptr %arrayidx2, align 8
  %and = and i32 %t.addr.06, 1
  %tobool.not = icmp eq i32 %and, 0
  %spec.select = select i1 %tobool.not, i32 %d, i32 %k.addr.07
  %add3 = add nsw i32 %j, %z.addr.05
  %inc = add nuw nsw i32 %i.08, 1
  %cmp.not.not = icmp slt i32 %i.08, %n
  br i1 %cmp.not.not, label %for.body, label %for.end.loopexit

for.end.loopexit:                                 ; preds = %for.body
  br label %for.end

for.end:                                          ; preds = %for.end.loopexit, %entry
  ret void
}

; Function Attrs: nounwind uwtable
define dso_local void @changing(ptr noalias noundef %a, ptr noalias noundef %q, i32 noundef %n, i32 noundef %k, i32 noundef %d) {
entry:
  %cmp.not5 = icmp slt i32 %n, 1
  br i1 %cmp.not5, label %for.end, label %for.body.preheader

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.body:                                         ; preds = %for.body.preheader, %for.body
  %i.07 = phi i32 [ %inc, %for.body ], [ 1, %for.body.preheader ]
  %k.addr.06 = phi i32 [ %spec.select, %for.body ], [ %k, %for.body.preheader ]
  %add = add nsw i32 %i.07, %k.addr.06
  %idxprom = sext i32 %add to i64
  %arrayidx = getelementptr inbounds [8 x i8], ptr %q, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %idxprom1 = zext nneg i32 %i.07 to i64
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %idxprom1
  store double %0, ptr %arrayidx2, align 8
  %and = and i32 %i.07, 4
  %tobool.not = icmp eq i32 %and, 0
  %spec.select = select i1 %tobool.not, i32 %k.addr.06, i32 %d
  %inc = add nuw nsw i32 %i.07, 1
  %cmp.not.not = icmp slt i32 %i.07, %n
  br i1 %cmp.not.not, label %for.body, label %for.end.loopexit

for.end.loopexit:                                 ; preds = %for.body
  br label %for.end

for.end:                                          ; preds = %for.end.loopexit, %entry
  ret void
}



