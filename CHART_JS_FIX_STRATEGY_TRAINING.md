# Chart.js "Chart is not defined" Error Fix for Strategy Training

## Issue Description
The strategy training dashboard was experiencing a "Chart is not defined" error during the status polling of training jobs. This error occurred because the JavaScript code was trying to use the Chart.js library before it was fully loaded.

## Root Cause
The error was occurring because:
1. The Chart.js library was not explicitly loaded with a script tag in the `strategy_training.html` file
2. There was no mechanism to check if Chart.js was loaded before trying to use it
3. Charts were created directly with `metricsChart = new Chart(ctx, {...})` without checking if Chart.js was loaded

## Solution Implemented
To fix this issue, we implemented a robust solution that ensures Chart.js is loaded before attempting to use it:

1. Added the Chart.js library at the beginning of the `{% block extra_js %}` section:
```html
{% block extra_js %}
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<script>
```

2. Added the `ensureChartJsLoaded()` function after the script tag:
```javascript
function ensureChartJsLoaded() {
  return new Promise((resolve) => {
    if (typeof Chart !== 'undefined') {
      resolve();
    } else {
      // Check again in 100ms
      setTimeout(() => ensureChartJsLoaded().then(resolve), 100);
    }
  });
}
```

3. Modified the chart creation in the `updateMetricsChart` function to use this function:
```javascript
if (!metricsChart) {
  const ctx = document.getElementById('metrics-chart').getContext('2d');
  ensureChartJsLoaded().then(() => {
    metricsChart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: labels,
        datasets: datasets
      },
      options: {
        responsive: true,
        scales: {
          y: {
            beginAtZero: true
          }
        }
      }
    });
  }).catch(error => {
    console.error('Error creating chart:', error);
  });
} else {
  metricsChart.data.labels = labels;
  metricsChart.data.datasets = datasets;
  metricsChart.update();
}
```

## Why This Solution Works
This solution addresses the timing issue by:
1. Explicitly loading the Chart.js library with a script tag
2. Checking if Chart.js is loaded before trying to use it
3. Using a Promise-based approach to wait for Chart.js to be available
4. Retrying the check every 100ms until Chart.js is loaded
5. Adding proper error handling to log any issues that might occur

This approach is more robust than simply adding the script tag because it actively verifies that Chart.js is available before attempting to use it, regardless of network conditions or loading timing.

## Expected Result
With this implementation, the "Chart is not defined" error should no longer occur during the status polling of training jobs. The charts in the strategy training dashboard should display correctly once Chart.js is loaded, even if there are delays in loading the library.

## Related Changes
This fix is similar to the one previously implemented in the `training_dashboard.html` file. By applying the same fix to the `strategy_training.html` file, we ensure consistent behavior across all parts of the application that use Chart.js.