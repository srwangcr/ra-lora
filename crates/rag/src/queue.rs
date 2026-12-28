//! Cola **lock-free** SPSC (single-producer / single-consumer) de capacidad
//! fija, pensada para desacoplar la ingesta de documentos (hilo productor, p.
//! ej. quien lee del motor o de la red) del indexado en CPU (hilo consumidor).
//!
//! Implementación clásica de ring buffer con contadores monótonos
//! `AtomicUsize` (`Acquire`/`Release`) y almacenamiento en `UnsafeCell`:
//!
//! * `try_push` sólo puede llamarlo **un** hilo productor.
//! * `try_pop` sólo puede llamarlo **un** hilo consumidor.
//! * Varios productores o consumidores requieren sincronización externa (o una
//!   cola MPMC); esta estructura prioriza el coste mínimo y cero locks.
//!
//! La capacidad se redondea a la siguiente potencia de dos (mínimo 1) para
//! indexar con máscara `& (cap - 1)`.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

#[repr(align(64))]
struct CachePadded<T>(T);

/// Cola lock-free SPSC de capacidad fija.
pub struct SpscQueue<T> {
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
    capacity: usize,
    /// Índice de escritura del productor (monótono, módulo `capacity`).
    tail: CachePadded<AtomicUsize>,
    /// Índice de lectura del consumidor (monótono, módulo `capacity`).
    head: CachePadded<AtomicUsize>,
}

// SAFETY: el acceso a cada ranura está sincronizado por los contadores
// atómicos con orden Release/Acquire y sólo hay un productor y un consumidor.
unsafe impl<T: Send> Sync for SpscQueue<T> {}
unsafe impl<T: Send> Send for SpscQueue<T> {}

impl<T> SpscQueue<T> {
    /// Crea una cola con capacidad `capacity` (redondeada a potencia de dos,
    /// mínimo 1).
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1).next_power_of_two();
        let mut buffer = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            buffer.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            buffer: buffer.into_boxed_slice(),
            mask: capacity - 1,
            capacity,
            tail: CachePadded(AtomicUsize::new(0)),
            head: CachePadded(AtomicUsize::new(0)),
        }
    }

    /// Capacidad efectiva (potencia de dos).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Número de elementos actualmente en la cola (estimación consistente para
    /// diagnóstico).
    pub fn len(&self) -> usize {
        let tail = self.tail.0.load(Ordering::Acquire);
        let head = self.head.0.load(Ordering::Acquire);
        tail.saturating_sub(head)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity
    }

    /// Intenta encolar `value`. Devuelve `Err(value)` si la cola está llena.
    ///
    /// Sólo debe llamarse desde el hilo productor.
    pub fn try_push(&self, value: T) -> Result<(), T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        // Empareja con el `Release` del consumidor al avanzar `head`.
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.capacity {
            return Err(value);
        }
        let slot = &self.buffer[tail & self.mask];
        // SAFETY: la ranura está libre (head <= tail < head + capacity) y sólo
        // este hilo productor escribe en ella.
        unsafe {
            (*slot.get()).write(value);
        }
        // Publica la escritura de la ranura antes de avanzar `tail`.
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Intenta desencolar un elemento. Devuelve `None` si la cola está vacía.
    ///
    /// Sólo debe llamarse desde el hilo consumidor.
    pub fn try_pop(&self) -> Option<T> {
        let head = self.head.0.load(Ordering::Relaxed);
        // Empareja con el `Release` del productor al avanzar `tail`.
        let tail = self.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let slot = &self.buffer[head & self.mask];
        // SAFETY: la ranura fue escrita por el productor y aún no consumida;
        // sólo este hilo consumidor la lee.
        let value = unsafe { (*slot.get()).assume_init_read() };
        // Libera la ranura para el productor.
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(value)
    }
}

impl<T> Drop for SpscQueue<T> {
    fn drop(&mut self) {
        // Destruye los elementos que sigan en la cola.
        let mut head = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        while head != tail {
            let slot = &self.buffer[head & self.mask];
            // SAFETY: la ranura contiene un valor inicializado no consumido.
            unsafe {
                (*slot.get()).assume_init_drop();
            }
            head = head.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn push_pop_and_capacity() {
        let q = SpscQueue::new(3);
        assert_eq!(q.capacity(), 4);
        assert!(q.is_empty());
        assert!(q.try_pop().is_none());

        for i in 0..4 {
            assert!(q.try_push(i).is_ok());
        }
        assert!(q.is_full());
        assert_eq!(q.try_push(99), Err(99));
        assert_eq!(q.len(), 4);
        for i in 0..4 {
            assert_eq!(q.try_pop(), Some(i));
        }
        assert!(q.is_empty());
        assert!(q.try_pop().is_none());
    }

    #[test]
    fn wraps_around_many_times() {
        let q = SpscQueue::new(4);
        let mut next_push = 0usize;
        let mut next_pop = 0usize;
        for round in 0..1000 {
            // Alterna ráfagas de llenado y vaciado.
            let burst = (round % 4) + 1;
            for _ in 0..burst {
                assert!(q.try_push(format!("v{next_push}")).is_ok());
                next_push += 1;
            }
            for _ in 0..burst {
                assert_eq!(q.try_pop(), Some(format!("v{next_pop}")));
                next_pop += 1;
            }
        }
    }

    #[test]
    fn drops_remaining_elements() {
        use std::sync::atomic::AtomicUsize;
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let q = SpscQueue::new(8);
            for _ in 0..5 {
                q.try_push(Counted(drops.clone())).ok().unwrap();
            }
            assert_eq!(q.len(), 5);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn concurrent_single_producer_single_consumer() {
        const N: usize = 200_000;
        let q = Arc::new(SpscQueue::<usize>::new(64));
        let producer = {
            let q = q.clone();
            std::thread::spawn(move || {
                let mut i = 0usize;
                while i < N {
                    if q.try_push(i).is_ok() {
                        i += 1;
                    } else {
                        std::hint::spin_loop();
                    }
                }
            })
        };
        let consumer = {
            let q = q.clone();
            std::thread::spawn(move || {
                let mut expected = 0usize;
                while expected < N {
                    match q.try_pop() {
                        Some(v) => {
                            assert_eq!(v, expected, "orden FIFO roto");
                            expected += 1;
                        }
                        None => std::hint::spin_loop(),
                    }
                }
            })
        };
        producer.join().unwrap();
        consumer.join().unwrap();
        assert!(q.is_empty());
    }
}
