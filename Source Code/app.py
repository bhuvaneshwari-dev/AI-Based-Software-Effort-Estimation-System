from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timezone
from ml_pipeline import CATEGORIES, MLPredictor, validate
from flask_wtf.csrf import CSRFProtect
import click
import math
import os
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

app.config["AI_ENABLED"] = os.getenv("AI_ENABLED", "true").lower() == "true"
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024
csrf = CSRFProtect(app)


def utc_now():
    # Existing SQLite timestamps are stored as naive UTC.
    return datetime.now(timezone.utc).replace(tzinfo=None)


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
    created_at = db.Column(db.DateTime, default=utc_now)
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
    created_at = db.Column(db.DateTime, default=utc_now)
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
    created_at = db.Column(db.DateTime, default=utc_now)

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
    created_at = db.Column(db.DateTime, default=utc_now)

# ==============================================================
# ML MODEL HANDLING
# ==============================================================

APP_TYPES, EXPERIENCES, TECHNOLOGIES, COMPLEXITIES = CATEGORIES.values()

# Fit once per process from the small local CSV. Legacy pickle files stay untouched.
ml_predictor = MLPredictor()

# ==============================================================
# AUTHENTICATION
# ==============================================================

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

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
            user.last_login = utc_now()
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
        role = "employee"  # Manager creation requires local CLI access.
        if not username or not email or not password or len(password) < 8 or password != request.form.get("confirm_password"):
            flash("Enter a username, email and matching passwords of at least 8 characters.", "danger")
            return redirect(url_for("register"))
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
                             now=utc_now())
    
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
                             now=utc_now())


@app.before_request
def validate_forms():
    if request.method != "POST" or not current_user.is_authenticated:
        return
    form = request.form
    try:
        if request.endpoint in ("predict", "create_task"):
            if not 1 <= len(form.get("project_name", "").strip()) <= 200:
                raise ValueError
            validate([int(form["project_size"]), form["app_type"], form["team_experience"],
                      form["technology"], form["complexity"]])
        if request.endpoint == "create_task" and current_user.role == "manager":
            datetime.strptime(form["deadline"], "%Y-%m-%d")
            employee_id = int(form["assigned_to"])
            if not 0 < employee_id < 2**63 or not User.query.filter_by(id=employee_id, role="employee").first():
                raise ValueError
            if form["priority"] not in ("Low", "Medium", "High"):
                raise ValueError
        if request.endpoint in ("add_report", "update_task_status"):
            if not 0 <= int(form["progress"]) <= 100:
                raise ValueError
            if request.endpoint == "update_task_status" and form["status"] not in ("Pending", "In Progress", "Completed"):
                raise ValueError
            if request.endpoint == "add_report":
                hours = float(form.get("hours_spent") or 0)
                if not math.isfinite(hours) or hours < 0 or not form["report_text"].strip():
                    raise ValueError
    except (KeyError, ValueError, OverflowError):
        return "Invalid form values. Go back and check your entries.", 400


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

@app.get("/simulation")
@login_required
def simulation_page():
    from simulation import benchmark

    size = request.args.get("size", "500")
    selected = {key: request.args.get(key, values[0]) for key, values in CATEGORIES.items()}
    try:
        size = int(size)
        validate([size, *selected.values()])
    except ValueError:
        return "Invalid project inputs.", 400
    # Lazy, separate models keep generated data out of the normal estimator.
    predictor, metrics, training, testing = benchmark()
    results = predictor.predict(size, *selected.values()) if request.args else None
    return render_template("simulation.html", metrics=metrics, training=training, testing=testing,
                           results=results, categories=CATEGORIES, selected=selected, size=size)


@app.get("/ai/assistant")
@login_required
def assistant():
    history = ProjectPrediction.query.filter_by(user_id=current_user.id).order_by(
        ProjectPrediction.id.desc()).limit(50).all()
    tasks = Task.query
    if current_user.role != "manager":
        tasks = tasks.filter_by(assigned_to=current_user.id)
    return render_template("assistant.html", history=history, tasks=tasks.order_by(Task.id.desc()).all())


@app.get("/estimate/<int:key>")
@login_required
def estimate(key):
    row = ProjectPrediction.query.filter_by(id=key, user_id=current_user.id).first_or_404()
    return render_template("prediction_result.html", predictions=saved_bands(row),
                           project_name=row.project_name, prediction_id=row.id, historical=True)


def saved_bands(row):
    return {
        label: {"Random Forest": getattr(row, f"predicted_{field}_rf"),
                "XGBoost": getattr(row, f"predicted_{field}_xgb")}
        for label, field in (("Estimated Time (Mo)", "time"),
                             ("Manpower", "manpower"), ("Estimated Cost", "cost"))
    }


@app.post('/ask')
@login_required
def ask():
    """Explain a saved prediction without persisting chat or scenario results."""
    if not app.config["AI_ENABLED"]:
        return jsonify(error="Copilot disabled"), 503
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
    estimates = saved_bands(row)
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
                             now=utc_now(),
                             app_types=APP_TYPES,
                             experiences=EXPERIENCES,
                             technologies=TECHNOLOGIES,
                             complexities=COMPLEXITIES)
    else:
        my_tasks = Task.query.filter_by(assigned_to=current_user.id).all()
        return render_template('my_tasks.html', 
                             tasks=my_tasks, 
                             now=utc_now())
    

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
    task = db.get_or_404(Task, task_id)
    
    if current_user.role == 'employee' and task.assigned_to != current_user.id:
        flash('You can only update your own tasks.', 'danger')
        return redirect(url_for('tasks'))
    
    status = request.form.get('status')
    progress = int(request.form.get('progress', 0))
    
    if status == "Completed":
        progress = 100
    elif progress == 100:
        status = "Completed"
    else:
        task.completed_at = None
    task.status = status
    task.progress = progress
    
    if status == 'In Progress' and not task.started_at:
        task.started_at = utc_now()
    elif status == 'Completed':
        task.completed_at = utc_now()
    
    db.session.commit()
    flash('Task status updated successfully!', 'success')
    return redirect(url_for('tasks'))

@app.route('/add_report/<int:task_id>', methods=['POST'])
@login_required
@role_required('employee')
def add_report(task_id):
    task = db.get_or_404(Task, task_id)
    
    if task.assigned_to != current_user.id:
        flash('You can only report on your assigned tasks.', 'danger')
        return redirect(url_for('tasks'))
    
    report_text = request.form.get('report_text')
    progress = int(request.form.get('progress'))
    hours_spent = float(request.form.get("hours_spent") or 0)
    challenges = request.form.get('challenges')
    next_steps = request.form.get('next_steps')
    
    # Free text such as "not completed" must never close the task.
    if progress == 100:
        task.status = 'Completed'
        task.completed_at = utc_now()
        flash('✅ Task marked as COMPLETED!', 'success')
    else:
        task.completed_at = None
        task.status = 'In Progress'
        if not task.started_at:
            task.started_at = utc_now()
    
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
    task = db.get_or_404(Task, task_id)
    
    if current_user.role == 'employee' and task.assigned_to != current_user.id:
        flash('Access denied.', 'danger')
        return redirect(url_for('tasks'))
    
    reports = TaskReport.query.filter_by(task_id=task_id).order_by(TaskReport.created_at.desc()).all()
    from ai.agent import task_review
    return render_template("reports.html", task=task, reports=reports,
                           review=task_review(task, reports, utc_now().date()))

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

@app.cli.command("create-manager")
@click.argument("username")
@click.argument("email")
@click.password_option()
def create_manager(username, email, password):
    """Create a manager without shipping shared credentials."""
    db.create_all()
    if len(password) < 12:
        raise click.ClickException("Use at least 12 characters.")
    if User.query.filter((User.username == username) | (User.email == email)).first():
        raise click.ClickException("Username or email already in use.")
    db.session.add(User(username=username, full_name=username, email=email, role="manager",
                        password_hash=generate_password_hash(password)))
    db.session.commit()
    click.echo("Manager created.")


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=False, host="127.0.0.1", port=5000)
