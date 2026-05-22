# Dashboard Django App

## Overview
The Dashboard app is a supporting component of the Trading Bot project, implemented as a Django application. It is responsible for providing a user interface for visualizing and interacting with the trading bot system, allowing users to customize their dashboard experience according to their preferences.

## Models

### DashboardPreference
The `DashboardPreference` model stores user dashboard preferences:
- **Associated User**: Links to the Django User model
- **Layout Preferences**: Allows selection between Grid, List, or Compact layouts
- **Widget Settings**: Stores visibility settings for dashboard widgets as JSON
- **Refresh Interval**: Sets the auto-refresh interval in seconds
- **Timestamps**: Records when preferences were created and updated
- **Methods**: Includes functionality to get and set widget visibility settings

## Directory Structure
- **migrations/**: Database migration files
- **admin.py**: Django admin interface configuration
- **apps.py**: App configuration
- **models.py**: Data models
- **tests.py**: Unit tests
- **views.py**: View functions

## Integration
This app integrates with:
- **Django Auth**: For user authentication and management
- **market_data**: For displaying market data visualizations
- **bot_manager**: For showing bot status and monitoring sessions
- **signal_app**: For displaying trading signals
- **order**: For showing trade activities
- **execution**: For displaying trade executions
- **config_app**: For accessing configuration settings

## How It Works
1. The Dashboard app provides a central interface for the trading bot system
2. Users can log in and access their personalized dashboard
3. The dashboard displays widgets for different aspects of the system:
   - Market data and charts
   - Bot status and monitoring sessions
   - Trading signals and activities
   - System configuration
4. Users can customize their dashboard by:
   - Choosing a layout (Grid, List, or Compact)
   - Showing or hiding specific widgets
   - Setting the auto-refresh interval
5. Preferences are stored in the database and applied whenever the user logs in
6. The dashboard provides real-time updates based on the refresh interval

## Dashboard Components
1. **Header**: Navigation and user information
2. **Sidebar**: Quick access to different sections
3. **Widget Area**: Customizable area for displaying widgets
4. **Widgets**: Individual components showing specific information:
   - Market Data Widget: Shows current prices and charts
   - Bot Status Widget: Shows active bots and their status
   - Signal Widget: Shows recent trading signals
   - Trade Widget: Shows recent trade activities
   - Configuration Widget: Shows current configuration settings

## Key Features
- Personalized dashboard experience
- Customizable layout and widget visibility
- Real-time data updates
- User preference storage
- Responsive design for different screen sizes

## Future Development
- Advanced data visualization with interactive charts
- Real-time updates using WebSockets
- Additional widget types for more detailed information
- Dashboard themes and color schemes
- Export and sharing of dashboard configurations