from django.urls import path
from . import views

app_name = 'ml_strategy'

urlpatterns = [
    # Model Monitoring Dashboard
    path('', views.model_monitoring_dashboard, name='model_monitoring_dashboard'),
    path('model/<str:model_id>/', views.model_detail, name='model_detail'),
    path('model/<str:model_id>/activate/', views.activate_model, name='activate_model'),
    path('model/<str:model_id>/deactivate/', views.deactivate_model, name='deactivate_model'),
    path('model/<str:model_id>/retrain/', views.retrain_model, name='retrain_model'),
    path('model/<str:model_id>/delete/', views.delete_model, name='delete_model'),
    path('drift-report/<int:report_id>/', views.drift_report_detail, name='drift_report_detail'),

    # Model Training Interface
    path('training/', views.training_dashboard, name='training_dashboard'),
    path('training/interface/', views.model_training_interface, name='model_training_interface'),
    path('training/strategy/', views.strategy_training, name='strategy_training'),

    # Training API Endpoints
    path('api/start-training/', views.start_training, name='start_training'),
    path('api/training-status/<str:job_id>/', views.training_status, name='training_status'),
    path('api/stop-training/<str:job_id>/', views.stop_training, name='stop_training'),
    path('api/save-model/<str:job_id>/', views.save_model, name='save_model'),
    path('api/deploy-model/<str:model_id>/', views.deploy_model, name='deploy_model'),
    path('api/training/strategy/start/', views.start_strategy_training, name='start_strategy_training'),
    path('api/strategy_templates/<str:template_id>/', views.get_strategy_template, name='get_strategy_template'),

    # Performance Visualization
    path('model/<str:model_id>/performance/', views.model_performance, name='model_performance'),
    path('model/<str:model_id>/performance/chart/<str:chart_type>/', views.generate_performance_chart, name='generate_performance_chart'),

    # Feature Importance Analysis
    path('model/<str:model_id>/feature-importance/', views.feature_importance, name='feature_importance'),
    path('model/<str:model_id>/feature-importance/generate-chart/', views.generate_feature_importance_chart, name='generate_feature_importance_chart'),

    # Specific chart endpoints
    path('model/<str:model_id>/feature-importance/chart/', views.model_feature_importance_chart, name='model_feature_importance_chart'),
    path('model/<str:model_id>/performance/chart/confusion_matrix/', views.model_performance_chart_confusion_matrix, name='model_performance_chart_confusion_matrix'),
    path('model/<str:model_id>/performance/chart/roc_curve/', views.model_performance_chart_roc_curve, name='model_performance_chart_roc_curve'),

    # Model Serving API Endpoints
    path('api/predict/', views.predict, name='predict'),
    path('api/predict-batch/', views.predict_batch, name='predict_batch'),
    path('api/model-server-metrics/', views.model_server_metrics, name='model_server_metrics'),
    path('api/preload-model/', views.preload_model, name='preload_model'),

    # Alert Management
    path('alerts/', views.alert_list, name='alert_list'),
    path('alerts/<uuid:alert_id>/', views.alert_detail, name='alert_detail'),
    path('alerts/<uuid:alert_id>/acknowledge/', views.alert_acknowledge, name='alert_acknowledge'),
    path('alerts/<uuid:alert_id>/resolve/', views.alert_resolve, name='alert_resolve'),
    path('alerts/<uuid:alert_id>/dismiss/', views.alert_dismiss, name='alert_dismiss'),

    # Alert Configuration
    path('alert-configs/', views.alert_config_list, name='alert_config_list'),
    path('alert-configs/model/<uuid:model_id>/', views.alert_config_list, name='alert_config_list_by_model'),
    path('alert-configs/create/', views.alert_config_create, name='alert_config_create'),
    path('alert-configs/create/model/<uuid:model_id>/', views.alert_config_create, name='alert_config_create_for_model'),
    path('alert-configs/<uuid:config_id>/', views.alert_config_detail, name='alert_config_detail'),
    path('alert-configs/<uuid:config_id>/update/', views.alert_config_update, name='alert_config_update'),
    path('alert-configs/<uuid:config_id>/delete/', views.alert_config_delete, name='alert_config_delete'),
]
