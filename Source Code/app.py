import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import json
from functools import wraps

from pathlib import Path
from secrets import token_hex
from dotenv import load_dotenv
from ai.agent import answer

load_dotenv(Path(__file__).resolve().with_name(".env"))
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET_KEY') or token_hex(32)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///software_effort.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# ==============================================================
# DATABASE MODELS
# ==============================================================

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    full_name = db.Column(db.String(100))
    department = db.Column(db.String(100))
    avatar_color = db.Column(db.String(20), default='#1e88e5')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    
    assigned_tasks = db.relationship('Task', backref='assigned_employee', lazy=True, foreign_keys='Task.assigned_to')
    created_tasks = db.relationship('Task', backref='creator', lazy=True, foreign_keys='Task.created_by')
    task_reports = db.relationship('TaskReport', backref='reporting_employee', lazy=True, foreign_keys='TaskReport.employee_id')
    predictions = db.relationship('ProjectPrediction', backref='predicting_user', lazy=True)

class Task(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    project_name = db.Column(db.String(200), nullable=False)
    project_size = db.Column(db.Integer, nullable=False)
    app_type = db.Column(db.String(50), nullable=False)
    team_experience = db.Column(db.String(50), nullable=False)
    technology = db.Column(db.String(50), nullable=False)
    complexity = db.Column(db.String(50), nullable=False)
    
    predicted_time = db.Column(db.String(50))
    predicted_manpower = db.Column(db.String(50))
    predicted_cost = db.Column(db.String(50))
    
    status = db.Column(db.String(20), default='Pending')
    priority = db.Column(db.String(20), default='Medium')
    assigned_to = db.Column(db.Integer, db.ForeignKey('user.id'))
    created_by = db.Column(db.Integer, db.ForeignKey('user.id'))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    deadline = db.Column(db.DateTime)
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    progress = db.Column(db.Integer, default=0)
    
    reports = db.relationship('TaskReport', backref='task_reports', lazy=True)

class TaskReport(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    task_id = db.Column(db.Integer, db.ForeignKey('task.id'))
    employee_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    report_text = db.Column(db.Text, nullable=False)
    progress_percentage = db.Column(db.Integer, default=0)
    hours_spent = db.Column(db.Float, default=0)
    challenges = db.Column(db.Text)
    next_steps = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class ProjectPrediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    project_name = db.Column(db.String(200))
    project_size = db.Column(db.Integer)
    app_type = db.Column(db.String(50))
    team_experience = db.Column(db.String(50))
    technology = db.Column(db.String(50))
    complexity = db.Column(db.String(50))
    predicted_time_rf = db.Column(db.String(50))
    predicted_time_xgb = db.Column(db.String(50))
    predicted_manpower_rf = db.Column(db.String(50))
    predicted_manpower_xgb = db.Column(db.String(50))
    predicted_cost_rf = db.Column(db.String(50))
    predicted_cost_xgb = db.Column(db.String(50))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# ==============================================================
# ML MODEL HANDLING
# ==============================================================

APP_TYPES = ['AI/ML Platform', 'Cloud SaaS', 'E-commerce',
             'FinTech', 'Internal Tool', 'Mobile App']
EXPERIENCES = ['Expert', 'Intermediate', 'Junior', 'Mixed']
TECHNOLOGIES = ['Go/Angular', 'Java/Spring', 'Node.js/React',
                'PHP/Laravel', 'Python/Django', 'Ruby on Rails']
COMPLEXITIES = ['High', 'Low', 'Medium', 'Very High']

class MLPredictor:
    def __init__(self):
        self.rf_models = None
        self.xgb_models = None
        self.le_dict = {}
        self.load_models()
    
    def load_models(self):
        try:
            if os.path.exists('random_forest.pkl'):
                with open('random_forest.pkl', 'rb') as f:
                    self.rf_models = pickle.load(f)
                print("✓ Loaded random_forest.pkl")
            
            if os.path.exists('xgboost.pkl'):
                with open('xgboost.pkl', 'rb') as f:
                    self.xgb_models = pickle.load(f)
                print("✓ Loaded xgboost.pkl")
            
            self.create_label_encoders()
            print("\n✅ All models loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return False
    
    def create_label_encoders(self):
        for col, options in [('App Type', APP_TYPES), 
                             ('Team Experience', EXPERIENCES),
                             ('Technology', TECHNOLOGIES),
                             ('Complexity', COMPLEXITIES)]:
            le = LabelEncoder()
            le.fit(options)
            self.le_dict[col] = le
    
    def predict(self, project_size, app_type, team_experience, technology, complexity):
        try:
            app_enc = self.le_dict['App Type'].transform([app_type])[0]
            exp_enc = self.le_dict['Team Experience'].transform([team_experience])[0]
            tech_enc = self.le_dict['Technology'].transform([technology])[0]
            comp_enc = self.le_dict['Complexity'].transform([complexity])[0]
            
            results = {}
            
            for target in ['Estimated Time (Mo)', 'Manpower', 'Estimated Cost']:
                if target in self.rf_models:
                    feature_vector = np.array([[
                        project_size, app_enc, exp_enc, tech_enc, comp_enc,
                        0, 0, 0, 0, 0, 0
                    ]])
                    
                    rf_pred = self.rf_models[target].predict(feature_vector)
                    xgb_pred = self.xgb_models[target].predict(feature_vector)
                    
                    results[target] = {
                        'Random Forest': self.decode_prediction(target, rf_pred[0]),
                        'XGBoost': self.decode_prediction(target, xgb_pred[0])
                    }
            
            return results
        except Exception as e:
            print(f"Prediction error: {e}")
            return None
    
    def decode_prediction(self, target, pred_value):
        if target == 'Estimated Time (Mo)':
            mapping = {0: 'Short (<=20 mo)', 1: 'Medium (21-40 mo)',
                      2: 'Long (41-60 mo)', 3: 'Very Long (>60 mo)'}
        elif target == 'Manpower':
            mapping = {0: 'Low (2-11 members)', 1: 'High (12-20 members)'}
        elif target == 'Estimated Cost':
            mapping = {0: 'Low (<Rs5L)', 1: 'Medium (Rs5-15L)',
                      2: 'High (Rs15-30L)', 3: 'Very High (>Rs30L)'}
        else:
            mapping = {}
        return mapping.get(pred_value, str(pred_value))

ml_predictor = MLPredictor()

# ==============================================================
# AUTHENTICATION
# ==============================================================

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated:
                flash('Please login to access this page.', 'warning')
                return redirect(url_for('login'))
            if current_user.role not in roles:
                flash('You do not have permission to access this page.', 'danger')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# ==============================================================
# ROUTES
# ==============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            user.last_login = datetime.utcnow()
            db.session.commit()
            login_user(user)
            flash(f'Welcome back, {user.full_name or user.username}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        role = request.form.get('role')
        full_name = request.form.get('full_name')
        department = request.form.get('department')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'danger')
            return redirect(url_for('register'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return redirect(url_for('register'))
        
        user = User(
            username=username,
            email=email,
            password_hash=generate_password_hash(password),
            role=role,
            full_name=full_name,
            department=department
        )
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

from datetime import datetime

@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role == 'manager':
        # Get all employees
        employees = User.query.filter_by(role='employee').all()
        
        # Get all tasks
        all_tasks = Task.query.all()
        
        # Calculate stats
        total_tasks = len(all_tasks)
        pending_tasks = len([t for t in all_tasks if t.status == 'Pending'])
        in_progress_tasks = len([t for t in all_tasks if t.status == 'In Progress'])
        completed_tasks = len([t for t in all_tasks if t.status == 'Completed'])
        
        # Calculate employee statistics
        employee_stats = []
        for emp in employees:
            emp_tasks = Task.query.filter_by(assigned_to=emp.id).all()
            total = len(emp_tasks)
            completed = len([t for t in emp_tasks if t.status == 'Completed'])
            
            # Calculate average progress
            if total > 0:
                avg_progress = sum([t.progress for t in emp_tasks]) / total
            else:
                avg_progress = 0
            
            employee_stats.append({
                'name': emp.full_name or emp.username,
                'total': total,
                'completed': completed,
                'progress': round(avg_progress, 1)
            })
        
        # ========== ADD THESE MISSING VARIABLES ==========
        # Get priority counts
        high_priority = len([t for t in all_tasks if t.priority == 'High'])
        medium_priority = len([t for t in all_tasks if t.priority == 'Medium'])
        low_priority = len([t for t in all_tasks if t.priority == 'Low'])
        # ================================================
        
        # Get recent tasks
        recent_tasks = Task.query.order_by(Task.created_at.desc()).limit(5).all()
        
        # Debug print
        print("=" * 50)
        print("MANAGER DASHBOARD DATA:")
        print(f"Total Tasks: {total_tasks}")
        print(f"High Priority: {high_priority}")
        print(f"Medium Priority: {medium_priority}")
        print(f"Low Priority: {low_priority}")
        print(f"Employee Stats: {employee_stats}")
        print("=" * 50)
        
        return render_template('manager_dashboard.html',
                             total_tasks=total_tasks,
                             pending_tasks=pending_tasks,
                             in_progress_tasks=in_progress_tasks,
                             completed_tasks=completed_tasks,
                             employee_stats=employee_stats,
                             high_priority=high_priority,  # Now this is defined
                             medium_priority=medium_priority,  # Now this is defined
                             low_priority=low_priority,  # Now this is defined
                             recent_tasks=recent_tasks,
                             current_user=current_user,
                             now=datetime.now())
    
    else:
        # Employee dashboard
        my_tasks = Task.query.filter_by(assigned_to=current_user.id).all()
        pending = len([t for t in my_tasks if t.status == 'Pending'])
        in_progress = len([t for t in my_tasks if t.status == 'In Progress'])
        completed = len([t for t in my_tasks if t.status == 'Completed'])
        
        # Get recent reports
        recent_reports = TaskReport.query.filter_by(employee_id=current_user.id)\
                                     .order_by(TaskReport.created_at.desc()).limit(5).all()
        
        return render_template('employee_dashboard.html',
                             my_tasks=my_tasks,
                             pending=pending,
                             in_progress=in_progress,
                             completed=completed,
                             recent_reports=recent_reports,
                             current_user=current_user,
                             now=datetime.now())
    

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        project_name = request.form.get('project_name')
        project_size = int(request.form.get('project_size'))
        app_type = request.form.get('app_type')
        team_experience = request.form.get('team_experience')
        technology = request.form.get('technology')
        complexity = request.form.get('complexity')
        
        predictions = ml_predictor.predict(
            project_size, app_type, team_experience, technology, complexity
        )
        
        if predictions:
            prediction = ProjectPrediction(
                user_id=current_user.id,
                project_name=project_name,
                project_size=project_size,
                app_type=app_type,
                team_experience=team_experience,
                technology=technology,
                complexity=complexity,
                predicted_time_rf=predictions['Estimated Time (Mo)']['Random Forest'],
                predicted_time_xgb=predictions['Estimated Time (Mo)']['XGBoost'],
                predicted_manpower_rf=predictions['Manpower']['Random Forest'],
                predicted_manpower_xgb=predictions['Manpower']['XGBoost'],
                predicted_cost_rf=predictions['Estimated Cost']['Random Forest'],
                predicted_cost_xgb=predictions['Estimated Cost']['XGBoost']
            )
            db.session.add(prediction)
            db.session.commit()
            
            flash('Prediction completed successfully!', 'success')
            return render_template('prediction_result.html',
                                 predictions=predictions,
                                 prediction_id=prediction.id,
                                 project_name=project_name)
        else:
            flash('Error making prediction. Please try again.', 'danger')
    
    return render_template('predict.html',
                         app_types=APP_TYPES,
                         experiences=EXPERIENCES,
                         technologies=TECHNOLOGIES,
                         complexities=COMPLEXITIES)

@app.post('/ask')
@login_required
def ask():
    """Explain a saved prediction without persisting chat or scenario results."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object."), 400
    key = data.get("prediction_id")
    question = data.get("question")
    if type(key) is not int or not 0 < key < 2**63:
        return jsonify(error="Invalid prediction ID."), 400
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
        return jsonify(error="Enter a question of up to 1000 characters."), 400

    row = ProjectPrediction.query.filter_by(id=key, user_id=current_user.id).first_or_404()
    project = {
        "Project Size": row.project_size, "App Type": row.app_type,
        "Team Experience": row.team_experience, "Technology": row.technology,
        "Complexity": row.complexity,
    }
    estimates = {
        label: {"Random Forest": getattr(row, f"predicted_{field}_rf"),
                "XGBoost": getattr(row, f"predicted_{field}_xgb")}
        for label, field in (("Estimated Time (Mo)", "time"),
                             ("Manpower", "manpower"), ("Estimated Cost", "cost"))
    }
    choices = {"App Type": APP_TYPES, "Team Experience": EXPERIENCES,
               "Technology": TECHNOLOGIES, "Complexity": COMPLEXITIES}
    return jsonify(answer=answer(question.strip(), project, estimates, ml_predictor, choices))


@app.route('/tasks')
@login_required
def tasks():
    if current_user.role == 'manager':
        tasks = Task.query.order_by(Task.created_at.desc()).all()
        employees = User.query.filter_by(role='employee').all()
        return render_template('tasks.html', 
                             tasks=tasks, 
                             employees=employees, 
                             now=datetime.utcnow(),
                             app_types=APP_TYPES,
                             experiences=EXPERIENCES,
                             technologies=TECHNOLOGIES,
                             complexities=COMPLEXITIES)
    else:
        my_tasks = Task.query.filter_by(assigned_to=current_user.id).all()
        return render_template('my_tasks.html', 
                             tasks=my_tasks, 
                             now=datetime.utcnow())
    

@app.route('/create_task', methods=['POST'])
@login_required
@role_required('manager')
def create_task():
    project_name = request.form.get('project_name')
    project_size = int(request.form.get('project_size'))
    app_type = request.form.get('app_type')
    team_experience = request.form.get('team_experience')
    technology = request.form.get('technology')
    complexity = request.form.get('complexity')
    assigned_to = int(request.form.get('assigned_to'))
    priority = request.form.get('priority')
    deadline = datetime.strptime(request.form.get('deadline'), '%Y-%m-%d')
    
    predictions = ml_predictor.predict(
        project_size, app_type, team_experience, technology, complexity
    )
    
    task = Task(
        project_name=project_name,
        project_size=project_size,
        app_type=app_type,
        team_experience=team_experience,
        technology=technology,
        complexity=complexity,
        predicted_time=predictions['Estimated Time (Mo)']['Random Forest'] if predictions else 'N/A',
        predicted_manpower=predictions['Manpower']['Random Forest'] if predictions else 'N/A',
        predicted_cost=predictions['Estimated Cost']['Random Forest'] if predictions else 'N/A',
        assigned_to=assigned_to,
        created_by=current_user.id,
        priority=priority,
        deadline=deadline
    )
    
    db.session.add(task)
    db.session.commit()
    
    flash('Task created and assigned successfully!', 'success')
    return redirect(url_for('tasks'))

@app.route('/update_task_status/<int:task_id>', methods=['POST'])
@login_required
def update_task_status(task_id):
    task = Task.query.get_or_404(task_id)
    
    if current_user.role == 'employee' and task.assigned_to != current_user.id:
        flash('You can only update your own tasks.', 'danger')
        return redirect(url_for('tasks'))
    
    status = request.form.get('status')
    progress = int(request.form.get('progress', 0))
    
    task.status = status
    task.progress = progress
    
    if status == 'In Progress' and not task.started_at:
        task.started_at = datetime.utcnow()
    elif status == 'Completed':
        task.completed_at = datetime.utcnow()
    
    db.session.commit()
    flash('Task status updated successfully!', 'success')
    return redirect(url_for('tasks'))

@app.route('/add_report/<int:task_id>', methods=['POST'])
@login_required
@role_required('employee')
def add_report(task_id):
    task = Task.query.get_or_404(task_id)
    
    if task.assigned_to != current_user.id:
        flash('You can only report on your assigned tasks.', 'danger')
        return redirect(url_for('tasks'))
    
    report_text = request.form.get('report_text')
    progress = int(request.form.get('progress'))
    hours_spent = float(request.form.get('hours_spent', 0))
    challenges = request.form.get('challenges')
    next_steps = request.form.get('next_steps')
    
    # Check if report indicates completion
    completion_keywords = ['completed', 'finished', 'done', 'complete']
    text_indicates_completion = any(keyword in report_text.lower() for keyword in completion_keywords)
    
    # If report text says completed OR progress is 100, mark as complete
    if text_indicates_completion or progress >= 100:
        progress = 100
        task.status = 'Completed'
        task.completed_at = datetime.utcnow()
        flash('✅ Task marked as COMPLETED!', 'success')
    else:
        task.status = 'In Progress'
        if not task.started_at:
            task.started_at = datetime.utcnow()
    
    report = TaskReport(
        task_id=task_id,
        employee_id=current_user.id,
        report_text=report_text,
        progress_percentage=progress,
        hours_spent=hours_spent,
        challenges=challenges,
        next_steps=next_steps
    )
    
    task.progress = progress
    
    db.session.add(report)
    db.session.commit()
    
    flash('Report submitted successfully!', 'success')
    return redirect(url_for('tasks'))


@app.route('/view_reports/<int:task_id>')
@login_required
def view_reports(task_id):
    task = Task.query.get_or_404(task_id)
    
    if current_user.role == 'employee' and task.assigned_to != current_user.id:
        flash('Access denied.', 'danger')
        return redirect(url_for('tasks'))
    
    reports = TaskReport.query.filter_by(task_id=task_id).order_by(TaskReport.created_at.desc()).all()
    return render_template('reports.html', task=task, reports=reports)

@app.route('/analytics')
@login_required
@role_required('manager')
def analytics():
    total_tasks = Task.query.count()
    completed_tasks = Task.query.filter_by(status='Completed').count()
    
    priority_stats = db.session.query(Task.priority, db.func.count(Task.id))\
                   .group_by(Task.priority).all()
    
    status_stats = db.session.query(Task.status, db.func.count(Task.id))\
                  .group_by(Task.status).all()
    
    employees = User.query.filter_by(role='employee').all()
    employee_performance = []
    for emp in employees:
        tasks = Task.query.filter_by(assigned_to=emp.id).all()
        completed = sum(1 for t in tasks if t.status == 'Completed')
        total_reports = TaskReport.query.filter_by(employee_id=emp.id).count()
        total_hours = sum(r.hours_spent for r in TaskReport.query.filter_by(employee_id=emp.id).all())
        
        employee_performance.append({
            'name': emp.full_name or emp.username,
            'total_tasks': len(tasks),
            'completed': completed,
            'completion_rate': (completed / len(tasks) * 100) if tasks else 0,
            'total_reports': total_reports,
            'total_hours': total_hours
        })
    
    return render_template('analytics.html',
                         total_tasks=total_tasks,
                         completed_tasks=completed_tasks,
                         completion_rate=(completed_tasks / total_tasks * 100) if total_tasks else 0,
                         priority_stats=priority_stats,
                         status_stats=status_stats,
                         employee_performance=employee_performance)

@app.route('/profile')
@login_required
def profile():
    predictions = ProjectPrediction.query.filter_by(user_id=current_user.id)\
                .order_by(ProjectPrediction.created_at.desc()).limit(10).all()
    return render_template('profile.html', predictions=predictions)

def create_admin():
    admin = User.query.filter_by(username='admin').first()
    if not admin:
        admin = User(
            username='admin',
            email='admin@example.com',
            password_hash=generate_password_hash('admin123'),
            role='manager',
            full_name='System Administrator',
            department='IT'
        )
        db.session.add(admin)
        
        # Create a test employee
        employee = User(
            username='employee',
            email='employee@example.com',
            password_hash=generate_password_hash('employee123'),
            role='employee',
            full_name='John Employee',
            department='Engineering'
        )
        db.session.add(employee)
        db.session.commit()
        print("Default users created:")
        print("  Admin: username=admin, password=admin123")
        print("  Employee: username=employee, password=employee123")

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        create_admin()
    
    print("\n" + "="*50)
    print("🚀 SOFTWARE EFFORT ESTIMATION SYSTEM")
    print("="*50)
    print("\n📊 ML Models Status:")
    if ml_predictor.rf_models:
        print("  ✅ Random Forest models loaded")
    if ml_predictor.xgb_models:
        print("  ✅ XGBoost models loaded")
    print("\n👤 Default Credentials:")
    print("  Admin: admin / admin123")
    print("  Employee: employee / employee123")
    print("\n🌐 Starting Flask server...")
    print("="*50 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000)