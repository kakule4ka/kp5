import React, { useState } from 'react';
import MainLayout from '@/components/layout/MainLayout';
import ChatInterface from '@/components/assistant/ChatInterface';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Lightbulb, BookOpen, History } from 'lucide-react';
import type { ChatMode } from '@/library/utils';

const Assistant = () => {
  const [prefillPrompt, setPrefillPrompt] = useState<{ text: string; mode?: ChatMode; nonce: number } | null>(null);

  const insertPrompt = (text: string, mode?: ChatMode) => {
    setPrefillPrompt({ text, mode, nonce: Date.now() });
  };

  return (
    <MainLayout>
      <div className="container mx-auto p-4 md:p-6 space-y-6">
        <div>
          <h1 className="text-3xl font-bold tracking-tight mb-1">ИИ-ассистент</h1>
          <p className="text-muted-foreground">Интеллектуальный помощник для разработки нейронных сетей и RAG-ассистентов</p>
        </div>
        
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 items-start">
          <div className="lg:col-span-3 min-w-0">
            <div className="h-[75vh] min-w-0">
              <ChatInterface prefillPrompt={prefillPrompt} />
            </div>
          </div>
          
          <div className="space-y-6 min-w-0">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Lightbulb className="h-5 w-5 text-neural-accent" />
                  Подсказки
                </CardTitle>
                <CardDescription>Примеры запросов к ассистенту</CardDescription>
              </CardHeader>
              <CardContent className="p-4">
                <Tabs defaultValue="rag">
                  <TabsList className="grid grid-cols-4">
                    <TabsTrigger value="rag">RAG</TabsTrigger>
                    <TabsTrigger value="general">Общие</TabsTrigger>
                    <TabsTrigger value="models">Модели</TabsTrigger>
                    <TabsTrigger value="code">Код</TabsTrigger>
                  </TabsList>

                  <TabsContent value="rag" className="space-y-2 pt-2">
                    <div
                      onClick={() =>
                        insertPrompt(
                          "Требуется локальный русскоязычный RAG-ассистент по внутренней технической документации. Одновременно работают LLM, embedding и reranker. Данные нельзя передавать во внешние API. Сервер: NVIDIA GeForce RTX 5090, 64 ГБ RAM, Linux. Приоритет качество ответа при сохранении интерактивной скорости. Ожидается до пяти параллельных пользовательских сессий.",
                          "rag_designer"
                        )
                      }
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Сценарий 1: RAG-ассистент на RTX 5090 (32 ГБ VRAM)
                    </div>
                    <div
                      onClick={() =>
                        insertPrompt(
                          "Решение необходимо перенести на рабочую станцию с NVIDIA GeForce RTX 4090, 24 ГБ VRAM и 64 ГБ RAM. Требования к локальному запуску сохраняются. Допускается снижение параллелизма и использование CPU для embedding или reranker.",
                          "rag_designer"
                        )
                      }
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Сценарий 2: Перенос на RTX 4090 (24 ГБ VRAM)
                    </div>
                    <div
                      onClick={() =>
                        insertPrompt(
                          "Нужен корпоративный ассистент для поиска по базе файлов компании.",
                          "rag_designer"
                        )
                      }
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Тест уточняющих вопросов (Агент 1)
                    </div>
                  </TabsContent>
                  
                  <TabsContent value="general" className="space-y-2 pt-2">
                    <div
                      onClick={() => insertPrompt("Какую архитектуру выбрать для классификации изображений?")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Какую архитектуру выбрать для классификации изображений?
                    </div>
                    <div
                      onClick={() => insertPrompt("В чем разница между CNN и RNN?")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      В чем разница между CNN и RNN?
                    </div>
                    <div
                      onClick={() => insertPrompt("Как улучшить точность моей модели?")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Как улучшить точность моей модели?
                    </div>
                  </TabsContent>
                  
                  <TabsContent value="models" className="space-y-2 pt-2">
                    <div
                      onClick={() => insertPrompt("Какая модель лучше для распознавания лиц?")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Какая модель лучше для распознавания лиц?
                    </div>
                    <div
                      onClick={() => insertPrompt("Создай модель для классификации новостей")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Создай модель для классификации новостей
                    </div>
                    <div
                      onClick={() => insertPrompt("Как использовать трансферное обучение?")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Как использовать трансферное обучение?
                    </div>
                  </TabsContent>
                  
                  <TabsContent value="code" className="space-y-2 pt-2">
                    <div
                      onClick={() => insertPrompt("Пример кода для сверточной сети на TensorFlow")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Пример кода для сверточной сети на TensorFlow
                    </div>
                    <div
                      onClick={() => insertPrompt("Как реализовать слой внимания?")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Как реализовать слой внимания?
                    </div>
                    <div
                      onClick={() => insertPrompt("Оптимизация гиперпараметров с помощью кода")}
                      className="text-sm p-2 rounded bg-muted/50 cursor-pointer hover:bg-muted"
                    >
                      Оптимизация гиперпараметров с помощью кода
                    </div>
                  </TabsContent>
                </Tabs>
              </CardContent>
            </Card>
            
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <History className="h-5 w-5 text-neural-primary" />
                  История запросов
                </CardTitle>
              </CardHeader>
              <CardContent className="p-4">
                <div className="space-y-2">
                  <div className="text-sm p-2 rounded bg-muted/50 flex items-center justify-between">
                    <div className="truncate">О классификации текста</div>
                    <div className="text-xs text-muted-foreground">2 часа назад</div>
                  </div>
                  <div className="text-sm p-2 rounded bg-muted/50 flex items-center justify-between">
                    <div className="truncate">Сравнение RNN и LSTM</div>
                    <div className="text-xs text-muted-foreground">Вчера</div>
                  </div>
                  <div className="text-sm p-2 rounded bg-muted/50 flex items-center justify-between">
                    <div className="truncate">Архитектура трансформеров</div>
                    <div className="text-xs text-muted-foreground">3 дня назад</div>
                  </div>
                </div>
              </CardContent>
            </Card>
            
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <BookOpen className="h-5 w-5 text-neural-secondary" />
                  Ресурсы
                </CardTitle>
              </CardHeader>
              <CardContent className="p-4">
                <div className="space-y-2">
                  <a href="#" className="block text-sm p-2 rounded bg-muted/50 hover:bg-muted">
                    Руководство по глубокому обучению
                  </a>
                  <a href="#" className="block text-sm p-2 rounded bg-muted/50 hover:bg-muted">
                    Документация по API
                  </a>
                  <a href="#" className="block text-sm p-2 rounded bg-muted/50 hover:bg-muted">
                    Видеоуроки
                  </a>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </MainLayout>
  );
};

export default Assistant;