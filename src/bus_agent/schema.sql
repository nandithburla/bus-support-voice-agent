CREATE TABLE IF NOT EXISTS customers (
    id    serial PRIMARY KEY,
    name  text NOT NULL,
    phone text NOT NULL UNIQUE          -- E.164 format, matched against caller ID
);

CREATE TABLE IF NOT EXISTS trips (
    id            serial PRIMARY KEY,
    origin        text NOT NULL,
    destination   text NOT NULL,
    departs_at    timestamptz NOT NULL,
    boarding_at   text NOT NULL,        -- where to board
    delay_minutes integer NOT NULL DEFAULT 0 CHECK (delay_minutes >= 0),
    delay_exempt  boolean NOT NULL DEFAULT false,  -- road closure or natural disaster
    status        text NOT NULL DEFAULT 'scheduled' CHECK (status IN ('scheduled', 'cancelled'))
);

-- All amounts are in paise (1 rupee = 100 paise), so there are no rounding errors.
CREATE TABLE IF NOT EXISTS bookings (
    id          serial PRIMARY KEY,
    reference   text NOT NULL UNIQUE,
    customer_id integer NOT NULL REFERENCES customers,
    trip_id     integer NOT NULL REFERENCES trips,
    seat        text NOT NULL,
    fare        integer NOT NULL CHECK (fare > 0),
    fee         integer NOT NULL DEFAULT 0 CHECK (fee >= 0),
    status      text NOT NULL DEFAULT 'confirmed' CHECK (status IN ('confirmed', 'cancelled'))
);

-- One payout per booking, enforced by the database: a booking can never be paid twice.
CREATE TABLE IF NOT EXISTS payouts (
    id         serial PRIMARY KEY,
    booking_id integer NOT NULL UNIQUE REFERENCES bookings,
    kind       text NOT NULL CHECK (kind IN ('cancellation', 'delay_refund', 'delay_credit')),
    amount     integer NOT NULL CHECK (amount >= 0),
    call_id    text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS calls (
    id         text PRIMARY KEY,
    phone      text NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    ended_at   timestamptz,
    outcome    text,
    transcript jsonb NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS handoffs (
    id         serial PRIMARY KEY,
    call_id    text NOT NULL UNIQUE REFERENCES calls,
    reason     text NOT NULL,
    summary    text NOT NULL,
    callback   boolean NOT NULL,        -- true when nobody was on shift
    created_at timestamptz NOT NULL DEFAULT now()
);
