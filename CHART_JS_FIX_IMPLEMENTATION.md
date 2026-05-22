# Chart.js "Chart is not defined" Error Fix Implementation

## Issue Description
The training dashboard was experiencing a "Chart is not defined" error during the status polling of training jobs. This error occurred because the JavaScript code was trying to use the Chart.js library before it was fully loaded.

## Root Cause
Even though the Chart.js library was being loaded with a script tag at the beginning of the `{% block extra_js %}` section:
```html
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
```

The error was still occurring because:
1. External scripts load asynchronously by default
2. The polling for job status starts immediately when the page loads
3. The code was trying to create a chart using `new Chart(ctx, {...})` without checking if Chart.js was loaded

## Solution Implemented
To fix this issue, we implemented a robust solution that ensures Chart.js is loaded before attempting to use it:

1. Added a `ensureChartJsLoaded` function that returns a Promise which resolves when Chart.js is available:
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

2. Modified the chart initialization code in the `updateMetricsChart` function to use this function before creating a new Chart instance:
```javascript
if (!metricsChart) {
  const ctx = document.getElementById('metrics-chart').getContext('2d');
  // Ensure Chart.js is loaded before creating the chart
  ensureChartJsLoaded().then(() => {
    metricsChart = new Chart(ctx, {
      // Chart configuration...
    });
  }).catch(error => {
    console.error('Error creating chart:', error);
  });
}
```

## Why This Solution Works
This solution addresses the timing issue by:
1. Explicitly checking if Chart.js is loaded before trying to use it
2. Using a Promise-based approach to wait for Chart.js to be available
3. Retrying the check every 100ms until Chart.js is loaded
4. Adding proper error handling to log any issues that might occur

This approach is more robust than simply adding the `defer` attribute to the script tag because it actively verifies that Chart.js is available before attempting to use it, regardless of network conditions or loading timing.

## Expected Result
With this implementation, the "Chart is not defined" error should no longer occur during the status polling of training jobs. The charts in the training dashboard should display correctly once Chart.js is loaded, even if there are delays in loading the library.