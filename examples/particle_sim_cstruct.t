# examples/particle_sim_cstruct.t — Zero-copy #[repr(C)] particle physics simulation
import cstruct
import time

fn main():
    Particle = cstruct.define("Particle", [
        ["x", "f64"],
        ["vx", "f64"],
        ["id", "i32"],
        ["flags", "u16"]
    ])

    count = 50000
    steps = 100
    dt = 0.016

    with Particle.alloc_array(count) as particles:
        for i in range(count):
            particles.set_f64(i, "x", float(i % 100) * 0.5)
            particles.set_f64(i, "vx", 1.25)

        t0 = time.clock()
        particles.axpy_f64("x", "vx", dt, steps)
        total_x = particles.sum_f64("x")
        elapsed_ms = (time.clock() - t0) * 1000.0

        print(f"Simulated {count} #[repr(C)] particles for {steps} steps in {elapsed_ms:.2f} ms")
        print(f"Particle[0].x = {particles.get_f64(0, 'x'):.4f}, Sum(x) = {total_x:.2f}")

main()
