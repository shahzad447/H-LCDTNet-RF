# same training loop as the notebook, with compiled steps and float32 feature arrays held in memory
if 0:
    pass
def train_model(build, data, tr, va, epochs=EPOCHS, tag='', loss_kind='focal', seed=SEED, yarr=None, jit=True):
    gc.collect(); set_seed(seed); keras.backend.clear_session()
    m = build(); steps = int(np.ceil(len(tr) / BATCH))
    opt = keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(HP['lr'], epochs * steps), weight_decay=HP['wd'])
    L = masked_focal(*bal_w(Y[tr])) if loss_kind == 'focal' else masked_focal(1., 1., gamma=0., smooth=0.)
    m.compile(opt, loss=L, jit_compile=jit)
    pf = tf.function(lambda x: m(x, training=False), jit_compile=jit)
    xv = [data.x(va, np.full(len(va), v)) for v in (0, 1)]
    t = lambda x: [tf.constant(q) for q in x] if isinstance(x, list) else tf.constant(x)
    xv = [t(x) for x in xv]
    hist = dict(loss=[], val_auc=[], val_bacc=[]); best = (-1, 0, None); rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        order = rng.permutation(tr); losses = []
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]; losses.append(float(np.ravel(m.train_on_batch(data.x(b, rng.integers(0, NV, len(b))), Y[b]))[0]))
        p = np.mean([pf(x).numpy().reshape(-1) for x in xv], 0); a = roc_auc_score(Y[va], p); ba = balanced_accuracy_score(Y[va], p >= 0.5)
        hist['loss'].append(np.mean(losses)); hist['val_auc'].append(a); hist['val_bacc'].append(ba)
        if a > best[0]: best = (a, ep, [w.copy() for w in m.get_weights()])
    m.set_weights(best[2]); return m, hist, best[1]
