use std::collections::HashMap;
use std::path::{Path, PathBuf};
use uuid::Uuid;

pub trait KeyStore: Send + Sync {
    fn get_current_key(&self) -> (String, Vec<u8>);
    fn rotate(&mut self) -> (String, Vec<u8>);
    fn get_key_by_id(&self, key_id: &str) -> Option<Vec<u8>>;
    fn list_key_ids(&self) -> Vec<String>;
}

pub struct FileKeyStore {
    path: PathBuf,
    current: String,
    keys: HashMap<String, Vec<u8>>,
}

impl FileKeyStore {
    pub fn new(store_path: impl AsRef<Path>) -> Self {
        let path = store_path.as_ref().to_path_buf();
        let mut store = Self { path, current: String::new(), keys: HashMap::new() };
        if store.path.exists() {
            store.load();
        } else {
            store.rotate();
        }
        store
    }

    fn save(&self) {
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let data = serde_json::json!({
            "current": self.current,
            "keys": self.keys.iter().map(|(k, v)| (k.clone(), hex::encode(v))).collect::<HashMap<_,_>>(),
        });
        let _ = std::fs::write(&self.path, serde_json::to_string_pretty(&data).unwrap_or_default());
    }

    fn load(&mut self) {
        if let Ok(text) = std::fs::read_to_string(&self.path) {
            if let Ok(data) = serde_json::from_str::<serde_json::Value>(&text) {
                self.current = data["current"].as_str().unwrap_or("").to_string();
                self.keys = data["keys"]
                    .as_object()
                    .map(|m| {
                        m.iter()
                            .filter_map(|(k, v)| {
                                v.as_str().and_then(|h| hex::decode(h).ok()).map(|b| (k.clone(), b))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
            }
        }
    }
}

impl KeyStore for FileKeyStore {
    fn get_current_key(&self) -> (String, Vec<u8>) {
        (self.current.clone(), self.keys[&self.current].clone())
    }

    fn rotate(&mut self) -> (String, Vec<u8>) {
        let key_id = Uuid::new_v4().to_string();
        let key_bytes: Vec<u8> = (0..32).map(|_| rand::random::<u8>()).collect();
        self.keys.insert(key_id.clone(), key_bytes.clone());
        self.current = key_id.clone();
        self.save();
        (key_id, key_bytes)
    }

    fn get_key_by_id(&self, key_id: &str) -> Option<Vec<u8>> {
        self.keys.get(key_id).cloned()
    }

    fn list_key_ids(&self) -> Vec<String> { self.keys.keys().cloned().collect() }
}

pub struct MemoryKeyStore {
    current: String,
    keys: HashMap<String, Vec<u8>>,
}

impl MemoryKeyStore {
    pub fn new() -> Self {
        let mut s = Self { current: String::new(), keys: HashMap::new() };
        s.rotate();
        s
    }
}

impl Default for MemoryKeyStore {
    fn default() -> Self { Self::new() }
}

impl KeyStore for MemoryKeyStore {
    fn get_current_key(&self) -> (String, Vec<u8>) {
        (self.current.clone(), self.keys[&self.current].clone())
    }

    fn rotate(&mut self) -> (String, Vec<u8>) {
        let key_id = Uuid::new_v4().to_string();
        let key_bytes: Vec<u8> = (0..32).map(|_| rand::random::<u8>()).collect();
        self.keys.insert(key_id.clone(), key_bytes.clone());
        self.current = key_id.clone();
        (key_id, key_bytes)
    }

    fn get_key_by_id(&self, key_id: &str) -> Option<Vec<u8>> {
        self.keys.get(key_id).cloned()
    }

    fn list_key_ids(&self) -> Vec<String> { self.keys.keys().cloned().collect() }
}
