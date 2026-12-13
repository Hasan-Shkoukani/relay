(() => {
  const status = document.getElementById('chart-status');
  if (!window.Chart) {
    status.textContent = 'Charts could not load. Evaluation values are available in the table below.';
    return;
  }
  const data = JSON.parse(document.getElementById('evaluation-data').textContent);
  const colors = ['#2878b5', '#ef963d', '#439a70'];
  const metrics = ['accuracy', 'precision', 'recall', 'f1'];
  const titles = { accuracy: 'Accuracy', precision: 'Precision', recall: 'Recall', f1: 'F1', exact_match: 'Exact match' };
  const backgroundPlugin = {
    id: 'whiteBackground',
    beforeDraw(chart) {
      const { ctx, width, height } = chart;
      ctx.save(); ctx.fillStyle = 'white'; ctx.fillRect(0, 0, width, height); ctx.restore();
    },
  };
  const labelsPlugin = {
    id: 'values',
    afterDatasetsDraw(chart) {
      const { ctx } = chart;
      ctx.save();
      ctx.fillStyle = '#333';
      ctx.font = '10px sans-serif';
      ctx.textAlign = 'center';
      chart.data.datasets.forEach((dataset, i) => {
        if (!chart.isDatasetVisible(i)) return;
        chart.getDatasetMeta(i).data.forEach((bar, j) => {
          ctx.fillText(dataset.data[j].toFixed(chart.options.plugins.values.decimals), bar.x, bar.y - 5);
        });
      });
      ctx.restore();
    },
  };
  function download(canvas, name) {
    const link = document.createElement('a');
    link.download = name + '.png';
    link.href = canvas.toDataURL('image/png');
    link.click();
  }
  function makeChart(parent, title, labels, values, latency = false, showValues = true) {
    const wrap = document.createElement('div');
    wrap.className = 'chart-wrap';
    const canvas = document.createElement('canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', title + '. Exact values are listed in the evaluation table.');
    wrap.append(canvas);
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Download PNG';
    button.addEventListener('click', () => download(canvas, title));
    parent.append(wrap, button);
    new Chart(canvas, {
      type: 'bar',
      data: { labels, datasets: data.models.map((model, i) => ({ label: model.name, backgroundColor: colors[i], data: values(model) })) },
      plugins: showValues ? [backgroundPlugin, labelsPlugin] : [backgroundPlugin],
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        layout: { padding: { top: 8 } },
        plugins: {
          title: { display: true, text: title, color: '#222' },
          legend: { position: 'bottom', labels: { boxWidth: 12 } },
          values: { decimals: latency ? 1 : 2 },
          tooltip: { callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)}${latency ? ' ms' : ''}` } },
        },
        scales: { y: { beginAtZero: true, ...(latency ? {} : { max: 1.12, ticks: { stepSize: 0.2, callback: value => value <= 1 ? value.toFixed(1) : '' } }), title: { display: true, text: latency ? 'Milliseconds / image (lower is better)' : 'Score (higher is better)' } }, x: { grid: { display: false }, ticks: { autoSkip: false } } },
      },
    });
    return canvas;
  }
  function card(parent) {
    const section = document.createElement('section');
    section.className = 'chart-card';
    parent.append(section);
    return section;
  }
  metrics.forEach(metric => makeChart(card(document.getElementById('separate')), `${titles[metric]} (image level, conf ${data.confidence})`, data.classes, model => data.classes.map(cls => model.classes[cls][metric])));
  const panels = ['precision', 'recall', 'f1'].map(metric => makeChart(document.getElementById('reference').appendChild(document.createElement('div')), `${titles[metric]} (image level, conf ${data.confidence})`, data.classes, model => data.classes.map(cls => model.classes[cls][metric])));
  document.getElementById('download-reference').addEventListener('click', () => {
    const canvas = document.createElement('canvas');
    canvas.width = panels.reduce((sum, c) => sum + c.width, 0);
    canvas.height = Math.max(...panels.map(c => c.height));
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'white'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    let x = 0;
    panels.forEach(c => { ctx.drawImage(c, x, 0); x += c.width; });
    download(canvas, 'precision-recall-f1-comparison');
  });
  makeChart(document.getElementById('combined'), 'All dental classes and metrics', data.classes.flatMap(cls => metrics.map(m => [cls, titles[m]])), model => data.classes.flatMap(cls => metrics.map(m => model.classes[cls][m])), false, false);
  makeChart(document.getElementById('overall'), 'Overall metrics (macro precision, recall and F1)', [...metrics, 'exact_match'].map(m => titles[m]), model => [...metrics, 'exact_match'].map(m => model.overall[m]));
  makeChart(document.getElementById('latency'), 'CPU inference time', ['All images'], model => [model.overall.latency], true);
  status.textContent = 'Charts ready. Click a legend label to toggle a model, or download a graph as PNG.';
})();
