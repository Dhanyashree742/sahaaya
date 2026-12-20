-- Sahaaya database schema (MySQL / XAMPP, InnoDB). Column names match the CSV files.
-- Every record is linked to a user through user_id / elder_id (foreign keys), and
-- records used for historical analysis carry a DATE or DATETIME timestamp.

CREATE TABLE accounts (
    user_id      INT PRIMARY KEY,
    name         VARCHAR(100) NOT NULL,
    email        VARCHAR(150),
    password_hash VARCHAR(255) DEFAULT NULL,
    role         VARCHAR(20) NOT NULL,          -- elderly / family / caregiver / admin
    phone        VARCHAR(30),
    is_approved  TINYINT(1),
    CONSTRAINT uq_accounts_email UNIQUE (email)
) ENGINE=InnoDB;

CREATE TABLE users (                            -- elderly users only
    user_id             INT PRIMARY KEY,
    age                 INT,
    conditions          VARCHAR(100),           -- e.g. 'diabetes;hypertension' or 'none'
    preferred_time      VARCHAR(20),            -- morning / afternoon / evening
    setting_preference  VARCHAR(20),            -- indoor / outdoor
    FOREIGN KEY (user_id) REFERENCES accounts(user_id)
) ENGINE=InnoDB;

CREATE TABLE health_profiles (
    user_id         INT PRIMARY KEY,
    date_of_birth   DATE,
    blood_group     VARCHAR(5),
    medical_history TEXT,
    allergies       VARCHAR(100),               -- NULL = none recorded
    FOREIGN KEY (user_id) REFERENCES users(user_id)
) ENGINE=InnoDB;

CREATE TABLE medications (
    medication_id INT PRIMARY KEY,
    user_id       INT NOT NULL,
    name          VARCHAR(100),
    dose          VARCHAR(50),
    frequency     VARCHAR(50),
    times         VARCHAR(50),
    start_date    DATE,
    UNIQUE KEY uq_medication_user (medication_id, user_id),   -- lets dose_logs check the medication belongs to the user
    FOREIGN KEY (user_id) REFERENCES users(user_id)
) ENGINE=InnoDB;

CREATE TABLE dose_logs (
    dose_id       INT AUTO_INCREMENT PRIMARY KEY,
    medication_id INT NOT NULL,
    user_id       INT NOT NULL,
    scheduled_at  DATETIME NOT NULL,
    status        VARCHAR(10) NOT NULL,         -- taken / delayed / missed
    taken_at      DATETIME NULL,                -- NULL for missed doses (intended)
    FOREIGN KEY (medication_id, user_id) REFERENCES medications(medication_id, user_id)
) ENGINE=InnoDB;

CREATE TABLE measurements (
    measurement_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id        INT NOT NULL,
    metric         VARCHAR(20) NOT NULL,        -- bp_systolic, bp_diastolic, pulse, blood_sugar, weight
    value          DOUBLE NOT NULL,
    measured_at    DATETIME NOT NULL,
    true_anomaly   TINYINT(1),                  -- planted label, used only to test anomaly detection
    FOREIGN KEY (user_id) REFERENCES users(user_id)
) ENGINE=InnoDB;

CREATE TABLE appointments (
    appointment_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id        INT NOT NULL,
    doctor_name    VARCHAR(100),
    appointment_at DATETIME,
    purpose        VARCHAR(150),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
) ENGINE=InnoDB;

CREATE TABLE activity_catalogue (
    activity_id          VARCHAR(20) PRIMARY KEY,
    name                 VARCHAR(150),
    category             VARCHAR(50),
    intensity            VARCHAR(20),
    duration_min         INT,
    suggested_time       VARCHAR(20),
    setting              VARCHAR(20),
    suitable_conditions  VARCHAR(150),
    excluded_conditions  VARCHAR(150),
    approval_required    VARCHAR(5),
    guidance_source      VARCHAR(255)
) ENGINE=InnoDB;

CREATE TABLE activity_logs (
    log_id         INT AUTO_INCREMENT PRIMARY KEY,
    user_id        INT NOT NULL,
    date           DATE NOT NULL,
    activity_id    VARCHAR(20) NOT NULL,
    scheduled_time VARCHAR(20),
    day_of_week    INT,
    status         VARCHAR(10) NOT NULL,        -- completed / skipped
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (activity_id) REFERENCES activity_catalogue(activity_id)
) ENGINE=InnoDB;

CREATE TABLE care_links (
    link_id  INT AUTO_INCREMENT PRIMARY KEY,
    elder_id INT NOT NULL,
    carer_id INT NOT NULL,
    relation VARCHAR(30),
    priority INT,
    UNIQUE KEY uq_elder_carer (elder_id, carer_id),
    FOREIGN KEY (elder_id) REFERENCES users(user_id),
    FOREIGN KEY (carer_id) REFERENCES accounts(user_id)
) ENGINE=InnoDB;

CREATE TABLE consents (
    consent_id          INT AUTO_INCREMENT PRIMARY KEY,
    elder_id            INT NOT NULL,
    grantee_id          INT NOT NULL,
    can_view_health     TINYINT(1),
    can_view_activity   TINYINT(1),
    can_view_medication TINYINT(1),
    UNIQUE KEY uq_elder_grantee (elder_id, grantee_id),
    FOREIGN KEY (elder_id) REFERENCES users(user_id),
    FOREIGN KEY (grantee_id) REFERENCES accounts(user_id)
) ENGINE=InnoDB;

CREATE TABLE tasks (
    task_id     INT PRIMARY KEY,
    elder_id    INT NOT NULL,
    created_by  INT,
    assigned_to INT,
    title       VARCHAR(200),
    created_at  DATETIME,
    due_at      DATETIME,
    status      VARCHAR(20),
    FOREIGN KEY (elder_id) REFERENCES users(user_id),
    FOREIGN KEY (created_by) REFERENCES accounts(user_id),
    FOREIGN KEY (assigned_to) REFERENCES accounts(user_id)
) ENGINE=InnoDB;

CREATE TABLE sos_requests (
    sos_id           INT PRIMARY KEY,
    elder_id         INT NOT NULL,
    created_at       DATETIME,
    status           VARCHAR(20),
    medical_snapshot TEXT,
    acknowledged_by  INT,
    acknowledged_at  DATETIME NULL,
    response_note    TEXT,
    resolved_at      DATETIME NULL,
    FOREIGN KEY (elder_id) REFERENCES users(user_id),
    FOREIGN KEY (acknowledged_by) REFERENCES accounts(user_id)
) ENGINE=InnoDB;

CREATE TABLE notifications (
    notification_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id         INT NOT NULL,
    type            VARCHAR(30),
    message         TEXT,
    related_type    VARCHAR(30),
    related_id      VARCHAR(30),
    is_read         TINYINT(1),
    created_at      DATETIME,
    FOREIGN KEY (user_id) REFERENCES accounts(user_id)
) ENGINE=InnoDB;

CREATE TABLE learning_resources (
    resource_id  VARCHAR(20) PRIMARY KEY,
    title        VARCHAR(200),
    category     VARCHAR(50),
    level        VARCHAR(20),
    type         VARCHAR(30),
    duration_min INT
) ENGINE=InnoDB;

CREATE TABLE resource_progress (
    progress_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id     INT NOT NULL,
    resource_id VARCHAR(20) NOT NULL,
    status      VARCHAR(20),
    updated_on  DATE,
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (resource_id) REFERENCES learning_resources(resource_id)
) ENGINE=InnoDB;

CREATE TABLE user_interests (
    interest_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id     INT NOT NULL,
    interest    VARCHAR(50),
    skill_level VARCHAR(20),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
) ENGINE=InnoDB;

CREATE TABLE query_phrases (
    phrase_id INT AUTO_INCREMENT PRIMARY KEY,
    text      VARCHAR(255) NOT NULL,
    intent    VARCHAR(50) NOT NULL,
    split     VARCHAR(10)                       -- train / test
) ENGINE=InnoDB;

CREATE INDEX idx_actlog_user_date ON activity_logs(user_id, date);
CREATE INDEX idx_dose_user_time   ON dose_logs(user_id, scheduled_at);
CREATE INDEX idx_meas_user_metric ON measurements(user_id, metric, measured_at);
CREATE INDEX idx_care_elder       ON care_links(elder_id);
CREATE INDEX idx_consent_elder    ON consents(elder_id, grantee_id);

CREATE TABLE id_sequences (
    sequence_name VARCHAR(50) PRIMARY KEY,
    next_value INT NOT NULL
) ENGINE=InnoDB;